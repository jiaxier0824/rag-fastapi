"""对齐三处存储：以 Chroma 切片和 uploads 原文件为准，修复 MySQL 文件管理记录。

背景：41 份课件是直接写入 Chroma 的（没有经过上传接口），MySQL 里没有它们的记录，
前端资料库因此看不到；同时 MySQL 里留着 5 条旧记录，它们的原文件和切片都已不存在。

规则（只动 MySQL，不改向量、不调 embedding）：
- 补记录：file_id 同时存在于 Chroma 和 uploads/、但 MySQL 没有 → 新增一条 completed 记录，
  file_id 沿用 Chroma 中的值，chunk_count 取 Chroma 中实际切片数；
- 孤儿记录：MySQL 有、但 Chroma 没有切片且原文件也不存在 → 只列出，加 ``--prune`` 才删除；
- 内容 MD5 已被另一条记录占用（同一内容重复）→ 跳过并提示，不猜测。

用法：
    python sync_file_records.py            # 只打印计划，不写库
    python sync_file_records.py --apply    # 补记录
    python sync_file_records.py --apply --prune  # 补记录并删除孤儿记录
"""

import argparse
import asyncio
import hashlib
import mimetypes
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from config.settings import settings


@dataclass(frozen=True)
class NewRecord:
    file_id: str
    filename: str
    path: Path
    md5: str
    file_size: int
    chunk_count: int


@dataclass(frozen=True)
class SyncPlan:
    to_insert: list[NewRecord]
    orphans: list[tuple[str, str]]          # (file_id, filename)
    duplicates: list[tuple[str, str]]       # (file_id, filename)，MD5 已被占用
    missing_upload: list[tuple[str, str]]   # Chroma 有切片但原文件不在 uploads/


def plan_sync(
    chroma_files: dict[str, tuple[str, int]],
    upload_paths: dict[str, Path],
    db_records: dict[str, tuple[str, str]],
) -> SyncPlan:
    """纯函数：比较三处存储，给出要新增和要清理的记录。

    chroma_files: file_id -> (原始文件名, 切片数)
    upload_paths: file_id -> 原文件路径
    db_records:   file_id -> (文件名, md5)
    """
    used_md5 = {md5 for _, md5 in db_records.values()}
    to_insert, duplicates, missing_upload = [], [], []
    for file_id, (filename, chunk_count) in sorted(chroma_files.items(), key=lambda item: item[1][0]):
        if file_id in db_records:
            continue
        path = upload_paths.get(file_id)
        if path is None:
            missing_upload.append((file_id, filename))
            continue
        content = path.read_bytes()
        md5 = hashlib.md5(content).hexdigest()
        if md5 in used_md5:
            duplicates.append((file_id, filename))
            continue
        used_md5.add(md5)
        to_insert.append(NewRecord(file_id, filename, path, md5, len(content), chunk_count))
    orphans = [
        (file_id, filename)
        for file_id, (filename, _) in sorted(db_records.items(), key=lambda item: item[1][0])
        if file_id not in chroma_files and file_id not in upload_paths
    ]
    return SyncPlan(to_insert, orphans, duplicates, missing_upload)


def read_chroma_files(collection_name: str) -> dict[str, tuple[str, int]]:
    import chromadb

    client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
    metadatas = client.get_collection(collection_name).get(include=["metadatas"])["metadatas"]
    counts = Counter(meta["file_id"] for meta in metadatas if meta and meta.get("file_id"))
    names = {meta["file_id"]: meta.get("source", "") for meta in metadatas if meta and meta.get("file_id")}
    return {file_id: (names[file_id], counts[file_id]) for file_id in counts}


def read_upload_paths(upload_dir: Path) -> dict[str, Path]:
    return {path.stem: path for path in upload_dir.iterdir() if path.is_file()}


async def run(apply: bool, prune: bool) -> None:
    from sqlalchemy import select

    from config.database import AsyncSessionLocal
    from crud import knowledge_file as crud
    from models.knowledge_file import KnowledgeFile

    chroma_files = read_chroma_files(settings.chroma_collection_name)
    upload_paths = read_upload_paths(Path(settings.upload_dir))
    async with AsyncSessionLocal() as db:
        records = (await db.execute(select(KnowledgeFile))).scalars().all()
        db_records = {r.file_id: (r.filename, r.md5) for r in records}
        plan = plan_sync(chroma_files, upload_paths, db_records)

        print(f"Chroma collection {settings.chroma_collection_name}: {len(chroma_files)} 个文件")
        print(f"uploads/: {len(upload_paths)} 个文件；MySQL: {len(db_records)} 条记录")
        print(f"待补记录 {len(plan.to_insert)} 条")
        for item in plan.to_insert:
            print(f"  + {item.filename}（{item.chunk_count} 个切片）")
        print(f"孤儿记录 {len(plan.orphans)} 条（原文件和切片都不存在）")
        for _, filename in plan.orphans:
            print(f"  - {filename}")
        for _, filename in plan.duplicates:
            print(f"  ! 跳过（内容 MD5 已存在）：{filename}")
        for _, filename in plan.missing_upload:
            print(f"  ! 跳过（uploads/ 中没有原文件）：{filename}")

        if not apply:
            print("\n未写入。确认无误后加 --apply（删除孤儿记录再加 --prune）。")
            return

        for item in plan.to_insert:
            content_type = mimetypes.guess_type(item.filename)[0] or "text/markdown"
            record = await crud.create_file(
                db=db,
                file_id=item.file_id,
                filename=item.filename,
                content_type=content_type,
                storage_path=str(item.path.resolve()),
                md5=item.md5,
                file_size=item.file_size,
            )
            await crud.update_file_status(db=db, file_record=record, status="completed", chunk_count=item.chunk_count)
        if prune:
            for file_id, _ in plan.orphans:
                record = await crud.get_file_by_file_id(db=db, file_id=file_id)
                if record is not None:
                    await crud.delete_file(db=db, file_record=record)
        await db.commit()
        print(f"\n已写入：新增 {len(plan.to_insert)} 条" + (f"，删除 {len(plan.orphans)} 条孤儿记录" if prune else ""))


def main() -> None:
    parser = argparse.ArgumentParser(description="以 Chroma 和 uploads/ 为准修复 MySQL 文件记录")
    parser.add_argument("--apply", action="store_true", help="实际写入 MySQL（默认只打印计划）")
    parser.add_argument("--prune", action="store_true", help="同时删除孤儿记录（需配合 --apply）")
    args = parser.parse_args()
    async def run_and_close() -> None:
        from config.database import async_engine

        try:
            await run(apply=args.apply, prune=args.prune)
        finally:
            # 在事件循环关闭前释放连接池，避免 aiomysql 在析构时报 “Event loop is closed”。
            await async_engine.dispose()

    asyncio.run(run_and_close())


if __name__ == "__main__":
    main()
