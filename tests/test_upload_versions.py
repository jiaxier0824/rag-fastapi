"""后台上传与同名文档版本更新：先写新版本、成功后才删旧版本；失败清理；并发收敛；重启恢复；版本号。

用内存替身代替 MySQL（CRUD 层）和 Chroma（知识库层），只验证服务层的编排顺序与状态变化。
真实 MySQL、Chroma 上的上传、替换和删除在本地联调时验证。
"""

import asyncio
from datetime import datetime
from types import SimpleNamespace

import pytest

from services import knowledge_file as service_module
from services.knowledge_file import KnowledgeFileService


class FakeCrud:
    """knowledge_file CRUD 的内存实现：记录按自增 id 保存。"""

    def __init__(self):
        self.records: dict[str, SimpleNamespace] = {}
        self.next_id = 1

    async def get_file_by_md5(self, db, md5):
        return next((r for r in self.records.values() if r.md5 == md5), None)

    async def get_file_by_file_id(self, db, file_id):
        return self.records.get(file_id)

    async def create_file(self, db, file_id, filename, content_type, storage_path, md5, file_size):
        record = SimpleNamespace(
            id=self.next_id, file_id=file_id, filename=filename, content_type=content_type,
            storage_path=storage_path, md5=md5, file_size=file_size, status="processing",
            chunk_count=0, error_message=None, created_at=datetime.now(), updated_at=datetime.now(),
        )
        self.next_id += 1
        self.records[file_id] = record
        return record

    async def update_file_status(self, db, file_record, status, chunk_count=0, error_message=None):
        file_record.status = status
        file_record.chunk_count = chunk_count
        file_record.error_message = error_message
        return file_record

    async def delete_file(self, db, file_record):
        self.records.pop(file_record.file_id, None)

    async def list_completed_by_filename(self, db, filename):
        return sorted(
            (r for r in self.records.values() if r.filename == filename and r.status == "completed"),
            key=lambda r: r.id,
        )

    async def list_files_by_status(self, db, status):
        return [r for r in self.records.values() if r.status == status]

    async def list_completed_file_ids(self, db):
        return sorted(r.file_id for r in self.records.values() if r.status == "completed")


class FakeKnowledgeBase:
    """Chroma 替身：按 file_id 保存切片；可以让指定文件的写入失败，或在写入时检查当时的库存。"""

    def __init__(self):
        self.chunks: dict[str, list[str]] = {}
        self.fail_for: set[str] = set()
        self.on_add = None

    def add_texts(self, data, filename, file_id=None):
        if self.on_add is not None:
            self.on_add(filename, file_id)
        if data.strip() in self.fail_for:
            raise RuntimeError("Embedding 服务暂时不可用")
        self.chunks[file_id] = [line for line in data.splitlines() if line.strip()]
        return [f"{file_id}-{index}" for index, _ in enumerate(self.chunks[file_id])]

    def delete_by_file_id(self, file_id):
        return len(self.chunks.pop(file_id, []))


class FakeSession:
    def __init__(self):
        self.commits = 0
        self.rollbacks = 0

    async def commit(self):
        self.commits += 1

    async def rollback(self):
        self.rollbacks += 1


class FakeSessionFactory:
    def __init__(self, session):
        self.session = session

    def __call__(self):
        return self

    async def __aenter__(self):
        return self.session

    async def __aexit__(self, *_args):
        return False


@pytest.fixture
def env(tmp_path, monkeypatch):
    crud = FakeCrud()
    monkeypatch.setattr(service_module, "knowledge_file_crud", crud)
    monkeypatch.setattr(service_module.settings, "upload_dir", str(tmp_path))
    knowledge_base = FakeKnowledgeBase()
    session = FakeSession()
    service = KnowledgeFileService(knowledge_base, session_factory=FakeSessionFactory(session))
    return SimpleNamespace(service=service, crud=crud, kb=knowledge_base, db=session, dir=tmp_path)


def run(coroutine):
    return asyncio.run(coroutine)


async def upload(env, filename: str, content: str, process: bool = True):
    record, accepted = await env.service.submit_upload(
        db=env.db, filename=filename, content_type="text/markdown", content_bytes=content.encode("utf-8"),
    )
    if accepted and process:
        await env.service.process_upload(record.file_id)
    return record, accepted


def test_submit_returns_immediately_with_a_processing_record(env):
    record, accepted = run(upload(env, "INFS7410_Week01.md", "第一周内容", process=False))
    assert accepted is True
    assert record.status == "processing"
    assert env.db.commits == 1  # 立即提交，前端马上能查到进度
    assert (env.dir / f"{record.file_id}.md").read_text(encoding="utf-8") == "第一周内容"
    assert env.kb.chunks == {}  # 切分和向量化还没有发生


def test_background_processing_completes_the_record(env):
    record, _ = run(upload(env, "INFS7410_Week01.md", "第一行\n第二行"))
    assert record.status == "completed"
    assert record.chunk_count == 2
    assert env.kb.chunks[record.file_id] == ["第一行", "第二行"]


def test_same_content_is_idempotent_while_processing_or_completed(env):
    first, _ = run(upload(env, "a.md", "同样的内容", process=False))
    again, accepted = run(upload(env, "a.md", "同样的内容"))
    assert accepted is False and again.file_id == first.file_id
    run(env.service.process_upload(first.file_id))
    third, accepted = run(upload(env, "renamed.md", "同样的内容"))
    assert accepted is False and third.file_id == first.file_id


def test_failure_cleans_chunks_and_file_and_records_the_reason(env):
    env.kb.fail_for.add("会失败的内容")
    record, _ = run(upload(env, "a.md", "会失败的内容"))
    assert record.status == "failed"
    assert "Embedding" in record.error_message
    assert env.kb.chunks == {}
    assert not (env.dir / f"{record.file_id}.md").exists()


def test_failed_content_can_be_uploaded_again(env):
    env.kb.fail_for.add("内容")
    failed, _ = run(upload(env, "a.md", "内容"))
    env.kb.fail_for.clear()
    retried, accepted = run(upload(env, "a.md", "内容"))
    assert accepted is True and retried.file_id != failed.file_id
    assert retried.status == "completed"
    assert failed.file_id not in env.crud.records


def test_new_version_is_written_before_the_old_one_is_removed(env):
    old, _ = run(upload(env, "INFS7410_Week01.md", "旧版内容"))
    seen_during_add = {}

    def check_inventory(filename, file_id):
        if file_id != old.file_id:
            # 写入新版本切片的那一刻，旧版本仍然在库里：不会出现两个版本都查不到的空窗。
            seen_during_add["old_present"] = old.file_id in env.kb.chunks

    env.kb.on_add = check_inventory
    new, _ = run(upload(env, "INFS7410_Week01.md", "新版内容"))

    assert seen_during_add == {"old_present": True}
    assert new.status == "completed"
    assert old.file_id not in env.crud.records          # MySQL 旧记录已删除
    assert old.file_id not in env.kb.chunks             # Chroma 旧切片已删除
    assert not (env.dir / f"{old.file_id}.md").exists()  # 旧原文件已删除
    assert env.kb.chunks[new.file_id] == ["新版内容"]


def test_failed_new_version_keeps_the_old_one(env):
    old, _ = run(upload(env, "a.md", "旧版"))
    env.kb.fail_for.add("新版")
    new, _ = run(upload(env, "a.md", "新版"))
    assert new.status == "failed"
    assert env.crud.records[old.file_id].status == "completed"
    assert env.kb.chunks[old.file_id] == ["旧版"]


def test_concurrent_versions_converge_to_the_last_uploaded(env):
    old, _ = run(upload(env, "a.md", "v1"))
    second, _ = run(upload(env, "a.md", "v2", process=False))
    third, _ = run(upload(env, "a.md", "v3", process=False))
    # 后上传的先处理完，先上传的后处理完：结果仍以最后上传的 v3 为准。
    run(env.service.process_upload(third.file_id))
    run(env.service.process_upload(second.file_id))
    completed = [r for r in env.crud.records.values() if r.filename == "a.md"]
    assert [r.file_id for r in completed] == [third.file_id]
    assert set(env.kb.chunks) == {third.file_id}


def test_startup_recovery_marks_interrupted_uploads_failed(env):
    stuck, _ = run(upload(env, "a.md", "处理到一半", process=False))
    env.kb.chunks[stuck.file_id] = ["部分切片"]  # 进程退出前可能已写入一部分
    assert run(env.service.recover_interrupted_uploads()) == 1
    assert stuck.status == "failed"
    assert "服务重启" in stuck.error_message
    assert env.kb.chunks == {}


def test_knowledge_version_changes_when_the_active_file_set_changes(env):
    run(upload(env, "a.md", "v1"))
    version_1, count_1 = run(env.service.knowledge_version(env.db))
    assert run(env.service.knowledge_version(env.db))[0] == version_1  # 没有变化时版本号稳定
    run(upload(env, "a.md", "v2"))  # 同名替换：文件数不变，但 file_id 集合变了
    version_2, count_2 = run(env.service.knowledge_version(env.db))
    assert (count_1, count_2) == (1, 1)
    assert version_2 != version_1
    run(upload(env, "b.md", "还在处理", process=False))
    assert run(env.service.knowledge_version(env.db))[0] == version_2  # 未完成的文件不计入
    assert len(version_2) == 16
