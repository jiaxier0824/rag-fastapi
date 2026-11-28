"""切片策略实验：用不同切片参数重建独立索引，再用同一套检索评测对比。

实验索引写在 ``evaluation/chroma_exp/``（已被 .gitignore 忽略），每种设置一个 collection，
不会读写线上的 ``chroma_db/`` 中的 ``rag`` collection。已建好的实验索引会被复用。

两个变量：
- chunk_size / chunk_overlap：切片大小
- header：是否在切片正文前加一行上下文标题，例如
  ``[DECO6500 Week07 | What The Evidence Can Tell You]``，让每个切片的向量和 BM25 词项
  都带上“属于哪门课、哪一周”的信息（contextual chunk header）。

用法（在项目根目录）：
    python -m evaluation.chunk_experiment
    python -m evaluation.chunk_experiment --setups ctx_1000 plain_500
"""

import argparse
import json
import logging

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import settings
from dependencies import get_embedding_model
from rebuild_index import source_files
from knowledge_base import build_chunk_header
from evaluation.retrieval_eval import (
    CONFIGS,
    RESULTS_DIR,
    apply_config,
    cache_query_embeddings,
    evaluate_case,
    load_cases,
    summarize,
)
from rag import RagService
from services.reranker import RerankService
from stores.vector_store import VectorStoreService


EVAL_DIR = Path(__file__).parent
EXP_PERSIST_DIR = EVAL_DIR / "chroma_exp"
QUERY_CACHE_PATH = EVAL_DIR / "query_cache.json"
ADD_BATCH = 100
# text-embedding-v4 单次最多 10 条；4 路并发缩短跨境调用的总等待时间。
EMBED_BATCH = 10
EMBED_WORKERS = 4

SETUPS = {
    "plain_1000": {"chunk_size": 1000, "chunk_overlap": 100, "header": False},
    "ctx_1000": {"chunk_size": 1000, "chunk_overlap": 100, "header": True},
    "plain_500": {"chunk_size": 500, "chunk_overlap": 50, "header": False},
    "ctx_500": {"chunk_size": 500, "chunk_overlap": 50, "header": True},
    "ctx_800": {"chunk_size": 800, "chunk_overlap": 80, "header": True},
}


def embed_parallel(texts: list[str]) -> list[list[float]]:
    """按 embedding 接口的批量上限分批，并发请求；返回顺序与输入一致。"""
    embedding = get_embedding_model()
    batches = [texts[i:i + EMBED_BATCH] for i in range(0, len(texts), EMBED_BATCH)]
    with ThreadPoolExecutor(max_workers=EMBED_WORKERS) as pool:
        results = list(pool.map(embedding.embed_documents, batches))
    return [vector for batch in results for vector in batch]


def build_index(name: str, setup: dict, files) -> Chroma:
    collection_name = f"exp_{name}"
    store = Chroma(
        collection_name=collection_name,
        embedding_function=get_embedding_model(),
        persist_directory=str(EXP_PERSIST_DIR),
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=setup["chunk_size"],
        chunk_overlap=setup["chunk_overlap"],
        separators=settings.separators,
        length_function=len,
    )
    texts, metadatas = [], []
    for file_id, source, path in files:
        chunks = splitter.split_text(path.read_text(encoding="utf-8"))
        header = build_chunk_header(source)
        for index, chunk in enumerate(chunks):
            texts.append(f"{header}\n{chunk}" if setup["header"] else chunk)
            metadatas.append({"source": source, "file_id": file_id, "chunk_index": index})

    # 只有切片数完全一致才复用；中途中断留下的半成品索引必须清空重建，否则评测会偏低。
    existing = len(store.get(include=[])["ids"])
    if existing == len(texts):
        print(f"{name}: 复用已有实验索引（{existing} 个切片）")
        return store
    if existing:
        print(f"{name}: 已有索引不完整（{existing}/{len(texts)}），清空重建")
        store.delete_collection()
        store = Chroma(
            collection_name=collection_name,
            embedding_function=get_embedding_model(),
            persist_directory=str(EXP_PERSIST_DIR),
        )

    vectors = embed_parallel(texts)
    for start in range(0, len(texts), ADD_BATCH):
        end = start + ADD_BATCH
        store._collection.add(
            ids=[str(uuid4()) for _ in texts[start:end]],
            embeddings=vectors[start:end],
            documents=texts[start:end],
            metadatas=metadatas[start:end],
        )
    print(f"{name}: 新建实验索引（{len(files)} 个文件，{len(texts)} 个切片）")
    return store


def rag_service_for(store: Chroma) -> RagService:
    vector_service = object.__new__(VectorStoreService)
    vector_service.embedding = get_embedding_model()
    vector_service.vector_store = store
    return RagService(
        vector_store_service=vector_service,
        rerank_service=RerankService(),
        trace_logger=None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--setups", nargs="+", choices=list(SETUPS), default=list(SETUPS))
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=["hybrid"])
    parser.add_argument("--label", default="chunking")
    args = parser.parse_args()

    logging.disable(logging.WARNING)
    cache_query_embeddings(get_embedding_model())
    cases = load_cases()
    queries = json.loads(QUERY_CACHE_PATH.read_text(encoding="utf-8"))
    files = source_files()
    report = {"label": args.label, "created_at": datetime.now(timezone.utc).isoformat(), "setups": {}}

    for name in args.setups:
        setup = SETUPS[name]
        rag_service = rag_service_for(build_index(name, setup, files))
        report["setups"][name] = {"setup": setup, "configs": {}}
        for config_name in args.configs:
            apply_config(rag_service, CONFIGS[config_name])
            results = [
                evaluate_case(rag_service, case, queries[case["question"]]) for case in cases
            ]
            summary = summarize(results)
            report["setups"][name]["configs"][config_name] = {"summary": summary, "cases": results}
            print(f"  {name:11s} {config_name:14s} {json.dumps(summary, ensure_ascii=False)}")

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"chunk_{args.label}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果已写入 {out_path}")


if __name__ == "__main__":
    main()
