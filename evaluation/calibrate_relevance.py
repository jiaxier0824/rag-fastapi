"""校准低相关度阈值：对比“资料中有答案”与“资料中没有答案”两组问题的最高 rerank 分数。

- 有答案：retrieval_cases.json 的 42 道知识题（复用 query_cache.json 中的检索词）；
- 没有答案：unanswerable_cases.json 的 7 道题（已用 grep 核实资料中不存在答案）。

对每道题走线上检索链路（开启 rerank），记录最终上下文中的最高分数，然后枚举阈值，
输出每个阈值下两组各有多少题会被标为 low_relevance。阈值只用于“提醒资料可能不相关”，
不拦截回答，所以优先保证有答案的题不被误标。

用法（在项目根目录）：
    python -m evaluation.calibrate_relevance
"""

import json
import logging
from pathlib import Path

from config.settings import settings
from dependencies import get_embedding_model, get_rag_service
from evaluation.retrieval_eval import (
    QUERY_CACHE_PATH,
    RESULTS_DIR,
    cache_query_embeddings,
    load_cases,
)


UNANSWERABLE_PATH = Path(__file__).with_name("unanswerable_cases.json")


def max_score(rag_service, question: str, retrieval_query: str | None) -> float | None:
    documents = rag_service.retrieve(question, retrieval_query=retrieval_query).documents
    scores = [d.metadata["relevance_score"] for d in documents if "relevance_score" in d.metadata]
    return max(scores) if scores else None


def main() -> None:
    logging.disable(logging.WARNING)
    if not settings.rerank_enabled or not settings.dashscope_workspace_id:
        raise SystemExit("需要开启 rerank（RERANK_ENABLED=true 且配置 DASHSCOPE_WORKSPACE_ID）")
    cache_query_embeddings(get_embedding_model())
    rag_service = get_rag_service()
    queries = json.loads(QUERY_CACHE_PATH.read_text(encoding="utf-8"))

    answerable = [
        {"id": case["id"], "score": max_score(rag_service, case["question"], queries.get(case["question"]))}
        for case in load_cases()
    ]
    unanswerable = [
        {"id": case["id"], "score": max_score(rag_service, case["question"], None)}
        for case in json.loads(UNANSWERABLE_PATH.read_text(encoding="utf-8"))
    ]

    def flagged(rows, threshold):
        return sum(row["score"] is not None and row["score"] < threshold for row in rows)

    thresholds = [round(value * 0.05, 2) for value in range(2, 19)]
    table = [
        {
            "threshold": threshold,
            "answerable_flagged": flagged(answerable, threshold),
            "unanswerable_flagged": flagged(unanswerable, threshold),
        }
        for threshold in thresholds
    ]
    report = {
        "answerable": sorted(answerable, key=lambda row: row["score"] or 0),
        "unanswerable": sorted(unanswerable, key=lambda row: row["score"] or 0),
        "thresholds": table,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / "relevance_calibration.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    def fmt(rows):
        return [round(row["score"], 3) if row["score"] is not None else None for row in rows]

    print("有答案（升序）:", fmt(report["answerable"]))
    print("无答案（升序）:", fmt(report["unanswerable"]))
    for row in table:
        print(row)
    print(f"结果已写入 {out_path}")


if __name__ == "__main__":
    main()
