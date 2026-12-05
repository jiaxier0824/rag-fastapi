"""知识文件的业务服务层。

一份上传文件存在于三个位置：
1. uploads/：完整原始文件，便于留档和未来重新处理；
2. MySQL：文件管理记录（名称、MD5、状态、路径、chunk 数等）；
3. Chroma：用于语义检索的文本切片与向量。

由于这三处没有共同事务，本层负责按顺序协调，并在失败时尽力补偿已完成的操作。

上传分两段：接口里只做查重、保存原文件、写入 processing 记录（很快），然后立即返回 file_id；
PDF 解析、切分、向量化放在后台任务里完成，前端按 file_id 轮询状态。

同名文件再次上传（内容不同）视为新版本：新版本入库成功后，才删除旧版本的切片、原文件和记录，
保证任何时刻都至少有一个版本可以检索。
"""

import asyncio
import hashlib
import logging

from pathlib import Path
from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession

from config.database import AsyncSessionLocal
from config.settings import settings
from crud import knowledge_file as knowledge_file_crud
from document_parser import pdf_to_markdown
from knowledge_base import KnowledgeBaseService
from models.knowledge_file import KnowledgeFile


logger = logging.getLogger(__name__)


def _extract_text(storage_path: Path, filename: str) -> str:
    """从保存的原文件取出待切分的文本：PDF 转成带页标记的 Markdown，txt/md 按 UTF-8 读取。"""
    if storage_path.suffix.lower() == ".pdf":
        return pdf_to_markdown(storage_path, Path(filename).stem)
    return storage_path.read_text(encoding="utf-8")


class KnowledgeFileService:
    """编排一份知识文件在本地文件、MySQL、Chroma 三处的生命周期。"""

    def __init__(
        self,
        knowledge_base_service: KnowledgeBaseService,
        session_factory=None,
    ):
        self.knowledge_base_service = (
            knowledge_base_service
        )
        # 后台任务和启动恢复用的 Session 工厂；默认是应用的 AsyncSessionLocal，测试可替换。
        self.session_factory = session_factory or AsyncSessionLocal

        self.upload_dir = Path(
            settings.upload_dir
        )

        self.upload_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    async def submit_upload(
        self,
        db: AsyncSession,
        filename: str,
        content_type: str,
        content_bytes: bytes,
    ) -> tuple[KnowledgeFile, bool]:
        """登记一次上传：查重、保存原始文件、写入 processing 记录并立即提交。

        返回 ``(file_record, accepted)``：accepted=True 表示已登记，需要交给后台任务
        ``process_upload`` 完成解析和入库；False 表示相同内容已经存在（或正在处理），
        直接返回旧记录。接口因此可以立即返回 file_id，不用等 PDF 解析和向量化。
        """
        # 文件名可以重复，内容 MD5 才用来判断是否上传过同一份内容。
        md5_value = hashlib.md5(content_bytes).hexdigest()
        existing_file = await knowledge_file_crud.get_file_by_md5(db=db, md5=md5_value)
        if existing_file is not None:
            if existing_file.status != "failed":
                # 已完成或正在处理：同一内容重复提交时返回同一条记录（幂等）。
                return existing_file, False
            # 上次处理失败的记录：它的切片和原文件在失败时已经清理，删掉记录后重新登记。
            await knowledge_file_crud.delete_file(db=db, file_record=existing_file)
            await db.commit()

        # file_id 是跨三处存储的业务关联键；它不同于 Chroma 为每个 chunk 分配的 document_id。
        file_id = str(uuid4())
        storage_path = self.upload_dir / f"{file_id}{Path(filename).suffix.lower()}"
        # 本地文件写入是阻塞 I/O；放到线程中避免阻塞 FastAPI 事件循环。
        await asyncio.to_thread(storage_path.write_bytes, content_bytes)
        try:
            file_record = await knowledge_file_crud.create_file(
                db=db,
                file_id=file_id,
                filename=filename,
                content_type=content_type,
                storage_path=str(storage_path.resolve()),
                md5=md5_value,
                file_size=len(content_bytes),
            )
            # 立即提交 processing 状态：前端拿到 file_id 后就能查询处理进度。
            await db.commit()
        except Exception:
            await db.rollback()
            await asyncio.to_thread(storage_path.unlink, missing_ok=True)
            raise
        return file_record, True

    async def process_upload(self, file_id: str) -> None:
        """后台任务：解析原文件 -> 切分 -> 向量化写入 Chroma -> 标记 completed -> 下线同名旧版本。

        后台任务在响应返回之后执行，不能再用请求里的数据库 Session，所以自己开一个。
        失败时清理已写入的切片和原文件，记录保留为 failed 并写明原因，前端轮询时能看到。
        """
        async with self.session_factory() as db:
            file_record = await knowledge_file_crud.get_file_by_file_id(db=db, file_id=file_id)
            if file_record is None or file_record.status != "processing":
                return
            storage_path = Path(file_record.storage_path)
            filename = file_record.filename
            try:
                # PDF 解析、切分、Embedding 和 Chroma 写入都可能阻塞，因此在线程中执行。
                content_text = await asyncio.to_thread(_extract_text, storage_path, filename)
                document_ids = await asyncio.to_thread(
                    self.knowledge_base_service.add_texts,
                    data=content_text,
                    filename=filename,
                    file_id=file_id,
                )
                # Chroma 成功后才把文件状态改为 completed，并记录实际被切出的 chunk 数量。
                await knowledge_file_crud.update_file_status(
                    db=db,
                    file_record=file_record,
                    status="completed",
                    chunk_count=len(document_ids),
                )
                await db.commit()
            except Exception as error:
                logger.exception("后台入库失败：file_id=%s", file_id)
                await db.rollback()
                await self._mark_failed(db, file_id, storage_path, str(error) or type(error).__name__)
                return

            # 新版本已经可以检索，再下线同名旧版本：先写新、后删旧，中间不会出现“查不到”的空窗。
            await self.retire_older_versions(db, filename)

    async def retire_older_versions(self, db: AsyncSession, filename: str) -> list[str]:
        """同名文件只保留最后上传（自增 id 最大）的已完成版本，其余逐个删除，返回被删除的 file_id。

        规则只看“谁最后上传”，不看谁先处理完：两个同名版本同时在后台处理时，
        无论完成顺序如何，最终都会收敛到最后上传的那个版本。
        """
        versions = await knowledge_file_crud.list_completed_by_filename(db=db, filename=filename)
        if len(versions) <= 1:
            return []
        newest_id = max(version.id for version in versions)
        retired = []
        for version in versions:
            if version.id == newest_id:
                continue
            try:
                # 复用删除流程：Chroma 切片 -> 原文件 -> MySQL 记录，失败时记为 delete_failed。
                await self.delete_file(db=db, file_id=version.file_id)
                retired.append(version.file_id)
            except Exception:
                logger.exception("下线旧版本失败，已记为 delete_failed：file_id=%s", version.file_id)
        return retired

    async def recover_interrupted_uploads(self) -> int:
        """服务启动时调用：上次进程退出时仍在 processing 的上传，后台任务已经丢失，标记为失败。

        只适用于单进程部署；多个 worker 时，一个 worker 重启会误判其他 worker 正在处理的任务。
        """
        async with self.session_factory() as db:
            records = await knowledge_file_crud.list_files_by_status(db=db, status="processing")
            for record in records:
                await self._mark_failed(
                    db, record.file_id, Path(record.storage_path), "服务重启，处理被中断，请重新上传"
                )
            return len(records)

    async def _mark_failed(self, db: AsyncSession, file_id: str, storage_path: Path, reason: str) -> None:
        """清理失败上传留下的切片和原文件，把记录标记为 failed。"""
        for cleanup in (
            lambda: self.knowledge_base_service.delete_by_file_id(file_id),
            lambda: storage_path.unlink(missing_ok=True),
        ):
            try:
                await asyncio.to_thread(cleanup)
            except Exception:
                logger.exception("清理失败上传的残留数据时出错：file_id=%s", file_id)
        try:
            record = await knowledge_file_crud.get_file_by_file_id(db=db, file_id=file_id)
            if record is not None:
                await knowledge_file_crud.update_file_status(
                    db=db, file_record=record, status="failed", error_message=reason[:500]
                )
                await db.commit()
        except Exception:
            await db.rollback()
            logger.exception("无法把上传标记为失败：file_id=%s", file_id)

    async def get_file(self, db: AsyncSession, file_id: str) -> KnowledgeFile | None:
        """按 file_id 读取一条记录，供前端轮询上传进度。"""
        return await knowledge_file_crud.get_file_by_file_id(db=db, file_id=file_id)

    async def knowledge_version(self, db: AsyncSession) -> tuple[str, int]:
        """知识库版本号：当前生效（completed）文件 file_id 集合的哈希，以及文件数。

        任何上传完成、旧版本下线或删除都会改变这个集合，版本号随之改变。调用方（Agent）
        把版本号放进缓存 key，版本一变，旧缓存自然不再命中。它由 MySQL 中的记录算出，
        不需要单独维护计数器，服务重启或多进程下也一致。
        """
        file_ids = await knowledge_file_crud.list_completed_file_ids(db=db)
        digest = hashlib.sha256(",".join(file_ids).encode("utf-8")).hexdigest()[:16]
        return digest, len(file_ids)

    async def delete_file(
        self,
        db: AsyncSession,
        file_id: str
    ) -> tuple[KnowledgeFile | None, int]:
        """删除一份文件在 Chroma、本地目录和 MySQL 的全部痕迹。

        找不到 file_id 时返回 ``(None, 0)``，由 Router 转换为 HTTP 404。删除失败不会悄悄
        吞掉：会尝试把 MySQL 状态记录成 ``delete_failed``，然后重新抛出异常。
        """

        # 先把状态提交为 deleting：若删除过程意外中断，数据库仍留下可排查的状态。
        file_record = (
            await knowledge_file_crud.get_file_by_file_id(
                db=db,
                file_id=file_id
            )
        )

        if file_record is None:
            return None, 0

        file_record = (
            await knowledge_file_crud.update_file_status(
                db=db,
                file_record=file_record,
                status="deleting"
            )
        )

        # 这次 commit 让 deleting 状态可见；即使进程中断，也能知道文件正处于何种阶段。
        await db.commit()

        try:
            # 删除顺序：Chroma 切片 -> 原始本地文件 -> MySQL 文件记录。
            deleted_chunks = await asyncio.to_thread(
                self.knowledge_base_service.delete_by_file_id,
                file_id
            )

            storage_path = Path(
                file_record.storage_path
            )

            await asyncio.to_thread(
                storage_path.unlink,
                missing_ok=True
            )

            await knowledge_file_crud.delete_file(
                db=db,
                file_record=file_record
            )

            await db.commit()

            return file_record, deleted_chunks

        except Exception as error:
            # 若失败，记录 delete_failed，方便之后人工或程序重试。
            await db.rollback()

            failed_record = (
                await knowledge_file_crud.get_file_by_file_id(
                    db=db,
                    file_id=file_id
                )
            )

            if failed_record is not None:
                await knowledge_file_crud.update_file_status(
                    db=db,
                    file_record=failed_record,
                    status="delete_failed",
                    error_message=str(error)
                )

                await db.commit()

            raise

    async def list_files(
        self,
        db: AsyncSession,
        offset: int = 0,
        limit: int = 20
    ) -> tuple[list[KnowledgeFile], int]:
        """读取文件列表。Service 保持统一入口，实际 SQL 查询委托 CRUD 层。"""
        return await knowledge_file_crud.list_files(
            db=db,
            offset=offset,
            limit=limit
        )
