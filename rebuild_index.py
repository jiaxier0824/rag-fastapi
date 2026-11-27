"""从 uploads 原文重建 Chroma 索引，用于切片策略变更后的迁移。

切片规则（例如加入上下文标题）改变后，旧 collection 中的切片不会自动更新。本脚本：
1. 只读访问来源 collection（默认旧的 ``rag``），取得 file_id -> 原始文件名映射；
2. 读取 ``uploads/{file_id}.md`` 原文，经正式入库代码 ``KnowledgeBaseService.add_texts``
   按当前配置重新切分，写入目标 collection（默认 ``settings.chroma_collection_name``）。

来源 collection 不会被修改，可随时把配置切回去回退。MySQL 文件记录沿用原 file_id；
由于标题在切分后才加入，切片数量与原记录的 chunk_count 一致。

用法（在项目根目录）：
    python rebuild_index.py
    python rebuild_index.py --source rag --target rag_ctx_v1
"""

import argparse
from pathlib import Path

from langchain_chroma import Chroma

from config.settings import settings
from dependencies import get_embedding_model
from knowledge_base import KnowledgeBaseService
from stores.vector_store import VectorStoreService


def source_files(source_collection: str = "rag") -> list[tuple[str, str, Path]]:
    """只读取来源 collection 的 metadata，返回 (file_id, 原始文件名, 原文路径)。"""
    store = Chroma(
        collection_name=source_collection,
        embedding_function=get_embedding_model(),
        persist_directory=settings.chroma_persist_dir,
    )
    mapping = {
        meta["file_id"]: meta["source"]
        for meta in store.get(include=["metadatas"]).get("metadatas", [])
        if meta and meta.get("file_id") and meta.get("source")
    }
    files = []
    for file_id, source in sorted(mapping.items(), key=lambda item: item[1]):
        path = Path(settings.upload_dir) / f"{file_id}.md"
        if path.is_file():
            files.append((file_id, source, path))
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default="rag")
    parser.add_argument("--target", default=settings.chroma_collection_name)
    args = parser.parse_args()
    if args.source == args.target:
        raise SystemExit("来源与目标 collection 不能相同，否则会覆盖可回退的旧索引")

    files = source_files(args.source)
    settings.chroma_collection_name = args.target
    vector_service = VectorStoreService(embedding=get_embedding_model())
    if vector_service.vector_store.get(include=[])["ids"]:
        raise SystemExit(f"目标 collection {args.target} 已有数据；为避免重复切片，请换名或先清空")

    knowledge_base = KnowledgeBaseService(vector_store_service=vector_service)
    total = 0
    for index, (file_id, source, path) in enumerate(files, start=1):
        chunk_ids = knowledge_base.add_texts(
            data=path.read_text(encoding="utf-8"),
            filename=source,
            file_id=file_id,
        )
        total += len(chunk_ids)
        print(f"[{index}/{len(files)}] {source}: {len(chunk_ids)} 个切片", flush=True)
    print(f"完成：{len(files)} 个文件，{total} 个切片写入 {args.target}")


if __name__ == "__main__":
    main()
