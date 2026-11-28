"""三处存储对齐：补记录、孤儿记录、MD5 重复、原文件缺失。"""

import hashlib

from sync_file_records import plan_sync


def test_plan_inserts_indexed_files_and_lists_orphans(tmp_path):
    (tmp_path / "a.md").write_text("alpha")
    (tmp_path / "b.md").write_text("beta")
    chroma = {"a": ("A_Week01.md", 3), "b": ("B_Week02.md", 5), "c": ("C_Week03.md", 2)}
    uploads = {"a": tmp_path / "a.md", "b": tmp_path / "b.md"}
    db = {"b": ("B_Week02.md", hashlib.md5(b"beta").hexdigest()), "old": ("old_summary.md", "x" * 32)}

    plan = plan_sync(chroma, uploads, db)

    # a：Chroma 和原文件都有、MySQL 没有 → 补；b：已有记录 → 不动；c：没有原文件 → 跳过。
    assert [(r.file_id, r.filename, r.chunk_count, r.file_size) for r in plan.to_insert] == [("a", "A_Week01.md", 3, 5)]
    assert plan.to_insert[0].md5 == hashlib.md5(b"alpha").hexdigest()
    assert plan.missing_upload == [("c", "C_Week03.md")]
    # old：既没有切片也没有原文件 → 孤儿记录。
    assert plan.orphans == [("old", "old_summary.md")]


def test_plan_skips_content_already_recorded_under_another_id(tmp_path):
    (tmp_path / "a.md").write_text("same")
    (tmp_path / "b.md").write_text("same")
    chroma = {"a": ("A.md", 1), "b": ("B.md", 1)}
    uploads = {"a": tmp_path / "a.md", "b": tmp_path / "b.md"}

    plan = plan_sync(chroma, uploads, {})

    # MySQL 的 md5 列唯一：同一内容只补第一条，第二条报告为重复，不猜测。
    assert [r.file_id for r in plan.to_insert] == ["a"]
    assert plan.duplicates == [("b", "B.md")]


def test_record_with_upload_but_no_chunks_is_not_an_orphan(tmp_path):
    (tmp_path / "p.md").write_text("pending")
    plan = plan_sync({}, {"p": tmp_path / "p.md"}, {"p": ("P.md", "y" * 32)})
    # 原文件还在（例如入库失败待重试），不能当孤儿删除。
    assert plan.orphans == []
