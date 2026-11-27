"""离线检索评测：只跑检索链路，不调用生成模型，衡量“该找的资料有没有找到”。

题集 ``retrieval_cases.json`` 复制自 Agent 项目的 42 道知识题（同一套 expected_sources 与
expected_keywords），因此检索结果可以和端到端问答结果对照。

指标（K = 最终交给生成模型的上下文条数，默认 3）：
- source_hit@K：最终上下文里是否出现期望来源文件
- source_MRR：期望来源第一次出现的排名倒数，越靠前越高
- candidate_source_hit：重排前的候选里是否有期望来源，用于判断问题出在召回还是重排
- keyword_recall：期望关键词组在最终上下文原文中被覆盖的比例
- evidence_hit：所有关键词组都被覆盖，记为“检索成功”
- noise_docs：最终上下文里少于 60 字符的切片数（页码等噪声）

限制：关键词按子串匹配，"13" 之类的短数字可能误命中；题集同时用于调优，
数字只能说明在这 42 题上的变化，不能外推为未知问题上的效果。

用法（在项目根目录）：
    python -m evaluation.retrieval_eval                 # 跑全部配置
    python -m evaluation.retrieval_eval --configs hybrid_rerank
"""

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from config.settings import settings
from dependencies import get_embedding_model, get_rag_service


EVAL_DIR = Path(__file__).parent
CASES_PATH = EVAL_DIR / "retrieval_cases.json"
QUERY_CACHE_PATH = EVAL_DIR / "query_cache.json"
RESULTS_DIR = EVAL_DIR / "results"
NOISE_MAX_CHARS = 60

CONFIGS = {
    "vector_only": {"vector": True, "bm25": False, "rerank": False},
    "bm25_only": {"vector": False, "bm25": True, "rerank": False},
    "hybrid": {"vector": True, "bm25": True, "rerank": False},
    "hybrid_rerank": {"vector": True, "bm25": True, "rerank": True},
}


def load_cases() -> list[dict]:
    return json.loads(CASES_PATH.read_text(encoding="utf-8"))


def keyword_groups(case: dict) -> list[list[str]]:
    """关键词既可能是单个字符串，也可能是“任一即可”的同义写法列表。"""
    return [
        group if isinstance(group, list) else [group]
        for group in case.get("expected_keywords", [])
    ]


def load_query_cache(rag_service, cases: list[dict]) -> dict[str, str]:
    """中文问题需要模型翻译成英文检索词；缓存后各配置使用完全相同的检索词。"""
    cache = (
        json.loads(QUERY_CACHE_PATH.read_text(encoding="utf-8"))
        if QUERY_CACHE_PATH.is_file()
        else {}
    )
    missing = [case["question"] for case in cases if case["question"] not in cache]
    for question in missing:
        cache[question] = rag_service._retrieval_query(question)
    if missing:
        QUERY_CACHE_PATH.write_text(
            json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return cache


def cache_query_embeddings(embedding) -> None:
    """同一检索词在各配置下的问题向量完全相同，只请求一次，避免重复跨境调用。"""
    original = embedding.embed_query
    cache: dict[str, list[float]] = {}

    def cached_embed_query(text: str) -> list[float]:
        if text not in cache:
            cache[text] = original(text)
        return cache[text]

    object.__setattr__(embedding, "embed_query", cached_embed_query)


def apply_config(rag_service, config: dict) -> None:
    """通过关闭某一路召回或重排做消融，其余代码保持线上原样。"""
    vector_service = rag_service.vector_service
    store = vector_service.vector_store
    # 每次先恢复原始方法，再按配置关闭某一路。
    store.__dict__.pop("similarity_search", None)
    vector_service.__dict__.pop("_rank_stored_documents", None)
    if not config["vector"]:
        store.similarity_search = lambda *args, **kwargs: []
    if not config["bm25"]:
        vector_service._rank_stored_documents = lambda *args, **kwargs: []
    settings.rerank_enabled = config["rerank"]


def evaluate_case(rag_service, case: dict, retrieval_query: str) -> dict:
    retrieval = rag_service.retrieve(case["question"], retrieval_query=retrieval_query)
    expected_sources = set(case.get("expected_sources", []))

    def first_rank(documents) -> int | None:
        for rank, document in enumerate(documents, start=1):
            if document.metadata.get("source") in expected_sources:
                return rank
        return None

    final_rank = first_rank(retrieval.documents)
    context = "\n".join(document.page_content for document in retrieval.documents).lower()
    groups = keyword_groups(case)
    covered = [any(term.lower() in context for term in group) for group in groups]

    return {
        "id": case["id"],
        "retrieval_query": retrieval.retrieval_query,
        "final_sources": [d.metadata.get("source") for d in retrieval.documents],
        "source_hit": final_rank is not None,
        "source_rr": 1 / final_rank if final_rank else 0.0,
        "candidate_source_hit": first_rank(retrieval.candidates) is not None,
        "keyword_recall": sum(covered) / len(groups) if groups else 1.0,
        "evidence_hit": all(covered),
        "missing_keywords": [g for g, ok in zip(groups, covered) if not ok],
        "noise_docs": sum(
            len(d.page_content.strip()) < NOISE_MAX_CHARS for d in retrieval.documents
        ),
        "context_chars": len(context),
        "timing_ms": retrieval.timing_ms,
    }


def summarize(results: list[dict]) -> dict:
    return {
        "cases": len(results),
        "source_hit": round(mean(r["source_hit"] for r in results), 4),
        "source_MRR": round(mean(r["source_rr"] for r in results), 4),
        "candidate_source_hit": round(mean(r["candidate_source_hit"] for r in results), 4),
        "keyword_recall": round(mean(r["keyword_recall"] for r in results), 4),
        "evidence_hit": round(mean(r["evidence_hit"] for r in results), 4),
        "noise_docs_total": sum(r["noise_docs"] for r in results),
        "avg_context_chars": round(mean(r["context_chars"] for r in results)),
        "avg_retrieval_ms": round(
            mean(
                r["timing_ms"].get("hybrid_total_ms", 0) + r["timing_ms"].get("rerank_ms", 0)
                for r in results
            ),
            1,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    parser.add_argument("--label", default="baseline", help="写入结果文件名，便于对比版本")
    args = parser.parse_args()

    logging.disable(logging.WARNING)
    rerank_available = bool(settings.dashscope_workspace_id) and bool(settings.dashscope_api_key)
    cache_query_embeddings(get_embedding_model())
    rag_service = get_rag_service()
    cases = load_cases()
    queries = load_query_cache(rag_service, cases)

    report = {
        "label": args.label,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "settings": {
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "chunk_context_header": settings.chunk_context_header,
            "chroma_collection_name": settings.chroma_collection_name,
            "retrieval_top_k": settings.retrieval_top_k,
            "retrieval_candidate_top_k": settings.retrieval_candidate_top_k,
            "retrieval_vector_top_k": settings.retrieval_vector_top_k,
            "retrieval_keyword_top_k": settings.retrieval_keyword_top_k,
            "rerank_model_name": settings.rerank_model_name,
        },
        "configs": {},
    }
    for name in args.configs:
        config = CONFIGS[name]
        if config["rerank"] and not rerank_available:
            print(f"跳过 {name}：未配置重排所需的 Workspace ID 或 API Key")
            continue
        apply_config(rag_service, config)
        results = [evaluate_case(rag_service, case, queries[case["question"]]) for case in cases]
        report["configs"][name] = {"summary": summarize(results), "cases": results}
        print(f"{name:14s} {json.dumps(report['configs'][name]['summary'], ensure_ascii=False)}")

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"retrieval_{args.label}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果已写入 {out_path}")


if __name__ == "__main__":
    main()
