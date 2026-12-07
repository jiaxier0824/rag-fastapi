"""检索词改写对照评测：中文原问题直接检索（A 组）vs 现有改写逻辑得到的英文检索词（B 组）。

要回答的问题：把中文问题改写成英文检索词，是否提高了证据命中率和最终回答得分。

只改变“检索输入”：
- A 组：retrieval_query = 原始中文问题；
- B 组：retrieval_query = evaluation/query_cache.json 中的英文检索词。这份缓存由线上的
  ``RagService._retrieval_query`` 生成，现有检索评测和回答评测用的也是它；这里固定使用，
  不重新生成，也不写回缓存文件。
检索输入同时用于向量检索、BM25 和 rerank（线上 ``RagService.retrieve`` 就是这样）；按“课程 + 周次”
限定资料范围时用的是原始问题（source_hint），两组相同。

两组共用：同一题集（retrieval_cases.json 的 42 题）、同一 Chroma 索引、同一检索与重排配置、
同一生成链（``RagService.rag_chain``，生成时输入的都是原始中文问题）和同一评分规则。
直接调用 RagService，不经过主 Agent、课程专家补查和 Agent 缓存。

评分规则原样复用，不复制、不修改：
- 证据命中：``retrieval_eval.evaluate_case``（期望关键词组是否都出现在最终上下文里，及来源命中、MRR 等）；
- 最终回答：``answer_eval.evaluate_case``（qwen-flash 生成，qwen-plus 裁判逐条判定完整度与忠实度，
  证据必须真实出现在答案或资料中；同时记录关键词规则是否通过）。这是**自动评分**。
两个函数都会先调用 ``rag_service.retrieve``：这里每组每题只真正检索一次，再用 ``FixedRetrieval``
把这次的结果交给两个函数，保证判证据和生成答案用的是同一批资料。

复核：A、B 两组“回答是否答全”结论不一致的题，用各自同一批资料再生成并评分 ``--recheck`` 次，
用来区分稳定的差异（来自检索结果）和生成环节本身的波动。

用法（在项目根目录）：
    python -m evaluation.query_rewrite_ab
    python -m evaluation.query_rewrite_ab --limit 2 --label smoke
结果：evaluation/results/query_rewrite_ab_<label>.json 与同名 .md 逐题报告。
"""

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from statistics import mean

from langchain_community.chat_models.tongyi import ChatTongyi

from config.settings import settings
from dependencies import get_rag_service
from evaluation import answer_eval, retrieval_eval
from evaluation.retrieval_eval import QUERY_CACHE_PATH, RESULTS_DIR, load_cases
from rag import _low_relevance


GROUPS = ("A_chinese", "B_rewritten")


class FixedRetrieval:
    """只返回预先算好的检索结果；生成仍用线上同一条 rag_chain。"""

    def __init__(self, rag_service, retrieval):
        self._retrieval = retrieval
        self.rag_chain = rag_service.rag_chain

    def retrieve(self, question, retrieval_query=None):
        return self._retrieval


def document_summary(document) -> dict:
    meta = document.metadata
    return {
        "source": meta.get("source"),
        "page_start": meta.get("page_start"),
        "page_end": meta.get("page_end"),
        "relevance_score": meta.get("relevance_score"),
        "content_sha256": sha256(document.page_content.encode("utf-8")).hexdigest()[:12],
        "excerpt": " ".join(document.page_content.split())[:200],
    }


def retrieve_both(rag_service, case: dict, rewritten: str) -> dict:
    queries = {"A_chinese": case["question"], "B_rewritten": rewritten}
    out = {}
    for group, query in queries.items():
        retrieval = rag_service.retrieve(case["question"], retrieval_query=query)
        out[group] = {
            "retrieval": retrieval,
            "evidence": retrieval_eval.evaluate_case(FixedRetrieval(rag_service, retrieval), case, query),
            "documents": [document_summary(d) for d in retrieval.documents],
            "candidate_sources": [d.metadata.get("source") for d in retrieval.candidates],
            "low_relevance": _low_relevance(retrieval.documents),
        }
    return out


def judge_answer(rag_service, judge_model, case: dict, retrieval, query: str) -> dict:
    return answer_eval.evaluate_case(FixedRetrieval(rag_service, retrieval), judge_model, case, query)


def fully_complete(answer: dict) -> bool | None:
    value = answer.get("completeness")
    return None if value is None else value == 1.0


def summarize(cases: list[dict], group: str) -> dict:
    ev = [c[group]["evidence"] for c in cases]
    ans = [c[group]["answer"] for c in cases]
    judged = [a for a in ans if a.get("completeness") is not None]
    n = len(cases)
    return {
        "cases": n,
        "evidence_hit": sum(e["evidence_hit"] for e in ev),
        "source_hit_at_3": sum(e["source_hit"] for e in ev),
        "candidate_source_hit": sum(e["candidate_source_hit"] for e in ev),
        "keyword_recall_avg": round(mean(e["keyword_recall"] for e in ev), 4),
        "source_MRR": round(mean(e["source_rr"] for e in ev), 4),
        "judged": len(judged),
        "fully_complete": sum(a["completeness"] == 1.0 for a in judged),
        "point_coverage_avg": round(mean(a["completeness"] for a in judged), 4) if judged else None,
        "faithfulness_avg": round(mean(a["faithfulness"] for a in judged), 4) if judged else None,
        "fully_faithful": sum(a["faithfulness"] == 1.0 for a in judged),
        "keyword_rule_pass": sum(a["keyword_rule_pass"] for a in ans),
        "judge_errors": sum(a.get("judge_error") is not None for a in ans),
    }


def change(a: bool | None, b: bool | None) -> str:
    if a is None or b is None:
        return "无法比较"
    if a == b:
        return "都对" if a else "都错"
    return "改写后变好" if b else "改写后变差"


def attribute(case: dict) -> str:
    """回答结论变化时，判断差异更可能出在检索还是生成。"""
    ans = change(fully_complete(case["A_chinese"]["answer"]), fully_complete(case["B_rewritten"]["answer"]))
    if ans not in ("改写后变好", "改写后变差"):
        return ""
    ev = change(case["A_chinese"]["evidence"]["evidence_hit"], case["B_rewritten"]["evidence"]["evidence_hit"])
    same_docs = case["doc_overlap"] == 1.0
    stable = case.get("recheck_stable")
    if ev == ans:
        cause = "检索（证据命中同向变化）"
    elif same_docs:
        cause = "生成（两组资料完全相同）"
    else:
        cause = "检索结果不同但证据规则未区分，需看资料与回答"
    if stable is False:
        cause += "；复核中结论不稳定，含生成波动"
    elif stable is True:
        cause += "；复核中结论稳定"
    return cause


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", default="rewrite_ab")
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 题，用于冒烟测试")
    parser.add_argument("--judge-model", default="qwen-plus")
    parser.add_argument("--workers", type=int, default=4, help="生成与评分的并发数（检索串行执行）")
    parser.add_argument("--recheck", type=int, default=2, help="结论不一致的题，每组再生成并评分的次数")
    args = parser.parse_args()

    logging.disable(logging.WARNING)
    rag_service = get_rag_service()
    judge_model = ChatTongyi(model=args.judge_model, api_key=settings.dashscope_api_key, temperature=0.0)
    rewritten = json.loads(QUERY_CACHE_PATH.read_text(encoding="utf-8"))
    cases = load_cases()[:args.limit]
    missing = [c["id"] for c in cases if c["question"] not in rewritten]
    if missing:
        raise SystemExit(f"query_cache.json 缺少这些题的改写结果：{missing}")

    # 第一步：检索（串行，避免并发访问 Chroma）。
    records = []
    for index, case in enumerate(cases, start=1):
        both = retrieve_both(rag_service, case, rewritten[case["question"]])
        a_hashes = {d["content_sha256"] for d in both["A_chinese"]["documents"]}
        b_hashes = {d["content_sha256"] for d in both["B_rewritten"]["documents"]}
        union = a_hashes | b_hashes
        records.append({
            "id": case["id"],
            "question": case["question"],
            "case": case,
            "doc_overlap": round(len(a_hashes & b_hashes) / len(union), 3) if union else 1.0,
            **both,
        })
        print(f"[retrieve {index}/{len(cases)}] {case['id']}: "
              f"A={both['A_chinese']['evidence']['evidence_hit']} B={both['B_rewritten']['evidence']['evidence_hit']}",
              flush=True)

    # 第二步：生成与评分（两组并发，互不影响）。
    jobs = [(r, g) for r in records for g in GROUPS]

    def run(job):
        record, group = job
        query = rewritten[record["question"]] if group == "B_rewritten" else record["question"]
        return judge_answer(rag_service, judge_model, record["case"], record[group]["retrieval"], query)

    with ThreadPoolExecutor(args.workers) as pool:
        for (record, group), answer in zip(jobs, pool.map(run, jobs)):
            record[group]["answer"] = answer
    print("generation and judging done", flush=True)

    # 第三步：复核结论不一致的题。
    disagree = [r for r in records if fully_complete(r["A_chinese"]["answer"]) != fully_complete(r["B_rewritten"]["answer"])]
    if args.recheck and disagree:
        recheck_jobs = [(r, g) for r in disagree for g in GROUPS for _ in range(args.recheck)]
        with ThreadPoolExecutor(args.workers) as pool:
            for (record, group), answer in zip(recheck_jobs, pool.map(run, recheck_jobs)):
                record[group].setdefault("recheck_fully_complete", []).append(fully_complete(answer))
        for record in disagree:
            a_runs = [fully_complete(record["A_chinese"]["answer"]), *record["A_chinese"]["recheck_fully_complete"]]
            b_runs = [fully_complete(record["B_rewritten"]["answer"]), *record["B_rewritten"]["recheck_fully_complete"]]
            # 稳定：每组多次结果都与首次一致。
            record["recheck_stable"] = len(set(a_runs)) == 1 and len(set(b_runs)) == 1
        print(f"recheck done for {len(disagree)} cases", flush=True)

    summary = {group: summarize(records, group) for group in GROUPS}
    summary["B_minus_A"] = {
        key: (round(summary["B_rewritten"][key] - summary["A_chinese"][key], 4)
              if isinstance(summary["A_chinese"][key], (int, float)) and summary["B_rewritten"][key] is not None
              and summary["A_chinese"][key] is not None else None)
        for key in summary["A_chinese"]
    }

    output_cases = []
    for record in records:
        row = {"id": record["id"], "question": record["question"],
               "expected_sources": record["case"].get("expected_sources", []),
               "expected_keywords": record["case"].get("expected_keywords", []),
               "doc_overlap": record["doc_overlap"], "recheck_stable": record.get("recheck_stable")}
        for group in GROUPS:
            g = record[group]
            row[group] = {
                "retrieval_query": g["evidence"]["retrieval_query"],
                "evidence": {k: v for k, v in g["evidence"].items() if k not in ("id", "timing_ms")},
                "documents": g["documents"],
                "candidate_sources": g["candidate_sources"],
                "low_relevance": g["low_relevance"],
                "answer": g["answer"].get("answer"),
                "fully_complete": fully_complete(g["answer"]),
                "completeness": g["answer"].get("completeness"),
                "faithfulness": g["answer"].get("faithfulness"),
                "keyword_rule_pass": g["answer"].get("keyword_rule_pass"),
                "missing_points": g["answer"].get("missing_points"),
                "unsupported_claims": g["answer"].get("unsupported_claims"),
                "judge_error": g["answer"].get("judge_error"),
                "recheck_fully_complete": g.get("recheck_fully_complete"),
            }
        row["evidence_change"] = change(row["A_chinese"]["evidence"]["evidence_hit"], row["B_rewritten"]["evidence"]["evidence_hit"])
        row["answer_change"] = change(row["A_chinese"]["fully_complete"], row["B_rewritten"]["fully_complete"])
        row["attribution"] = attribute(record)
        output_cases.append(row)

    report = {
        "label": args.label,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "design": "A: 原始中文问题作为检索输入；B: query_cache.json 中的英文改写。生成时两组都用原始中文问题。",
        "settings": {
            "chroma_collection_name": settings.chroma_collection_name,
            "rerank_enabled": settings.rerank_enabled,
            "rerank_model_name": settings.rerank_model_name,
            "retrieval_top_k": settings.retrieval_top_k,
            "retrieval_candidate_top_k": settings.retrieval_candidate_top_k,
            "generator_model": settings.chat_model_name,
            "judge_model": args.judge_model,
            "recheck": args.recheck,
        },
        "summary": summary,
        "cases": output_cases,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    json_path = RESULTS_DIR / f"query_rewrite_ab_{args.label}.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path = RESULTS_DIR / f"query_rewrite_ab_{args.label}.md"
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False))
    print(f"结果已写入 {json_path}\n逐题报告 {md_path}")


def render_markdown(report: dict) -> str:
    s = report["summary"]
    a, b, d = s["A_chinese"], s["B_rewritten"], s["B_minus_A"]
    n = a["cases"]
    lines = [
        f"# 检索词改写对照评测（{report['label']}）",
        "",
        f"- 生成时间（UTC）：{report['created_at']}",
        f"- 设计：{report['design']}",
        f"- 配置：{json.dumps(report['settings'], ensure_ascii=False)}",
        "",
        "| 指标 | A 中文直接检索 | B 英文改写检索 | B − A |",
        "|---|---|---|---|",
        f"| 证据命中（关键词组全在最终上下文） | {a['evidence_hit']}/{n} | {b['evidence_hit']}/{n} | {d['evidence_hit']:+} |",
        f"| 来源命中 @3 | {a['source_hit_at_3']}/{n} | {b['source_hit_at_3']}/{n} | {d['source_hit_at_3']:+} |",
        f"| 重排前候选含期望来源 | {a['candidate_source_hit']}/{n} | {b['candidate_source_hit']}/{n} | {d['candidate_source_hit']:+} |",
        f"| 关键词召回率（平均） | {a['keyword_recall_avg']} | {b['keyword_recall_avg']} | {d['keyword_recall_avg']:+} |",
        f"| 来源 MRR | {a['source_MRR']} | {b['source_MRR']} | {d['source_MRR']:+} |",
        f"| 回答答全（自动评分，裁判 {report['settings']['judge_model']}） | {a['fully_complete']}/{a['judged']} | {b['fully_complete']}/{b['judged']} | {d['fully_complete']:+} |",
        f"| 要点覆盖率（平均，自动评分） | {a['point_coverage_avg']} | {b['point_coverage_avg']} | {d['point_coverage_avg']:+} |",
        f"| 忠实度（平均，自动评分） | {a['faithfulness_avg']} | {b['faithfulness_avg']} | {d['faithfulness_avg']:+} |",
        f"| 关键词规则通过（规则评分） | {a['keyword_rule_pass']}/{n} | {b['keyword_rule_pass']}/{n} | {d['keyword_rule_pass']:+} |",
        f"| 裁判出错 | {a['judge_errors']} | {b['judge_errors']} | |",
        "",
        "## 逐题对照",
        "",
    ]
    for c in report["cases"]:
        lines += [
            f"### {c['id']}",
            "",
            f"- 原问题：{c['question']}",
            f"- 期望来源：{', '.join(c['expected_sources'])}；期望关键词：{json.dumps(c['expected_keywords'], ensure_ascii=False)}",
            f"- 证据：{c['evidence_change']}；回答：{c['answer_change']}；两组最终资料重合度：{c['doc_overlap']}"
            + (f"；归因：{c['attribution']}" if c["attribution"] else ""),
            "",
        ]
        for group, title in (("A_chinese", "A 中文直接检索"), ("B_rewritten", "B 英文改写检索")):
            g = c[group]
            ev = g["evidence"]
            docs = "；".join(
                f"{x['source']} p{x['page_start']}-{x['page_end']} (score {x['relevance_score']:.3f})"
                if isinstance(x["relevance_score"], (int, float)) else f"{x['source']} p{x['page_start']}-{x['page_end']}"
                for x in g["documents"]
            )
            lines += [
                f"**{title}**",
                f"- 检索词：{g['retrieval_query']}",
                f"- 最终资料：{docs}",
                f"- 证据命中：{ev['evidence_hit']}（来源命中 {ev['source_hit']}，缺失关键词 {json.dumps(ev['missing_keywords'], ensure_ascii=False)}）；低相关：{g['low_relevance']}",
                f"- 自动评分：答全 {g['fully_complete']}，要点覆盖 {g['completeness']}，忠实度 {g['faithfulness']}，关键词规则 {g['keyword_rule_pass']}"
                + (f"，缺失要点 {g['missing_points']}" if g.get("missing_points") else "")
                + (f"；复核 {g['recheck_fully_complete']}" if g.get("recheck_fully_complete") else ""),
                f"- 回答：{' '.join((g['answer'] or '').split())}",
                "",
            ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
