"""端到端回答质量评测：检索 + 生成，再由更强的模型逐条判定（LLM-as-judge）。

与检索评测互补：检索评测回答“该找的资料找到没有”，这里回答“最终答案好不好”。

每道题：
1. ``RagService.retrieve`` 走线上检索链路（复用 query_cache.json 中的检索词）；
2. ``RagService.rag_chain`` 用同一批资料生成答案（不写会话历史、不写请求日志）；
3. 裁判模型（默认 qwen-plus，强于生成用的 qwen-flash，减少自评偏差）做两项逐条判定：
   - 完整度：对每个期望要点判断是否覆盖，并从答案中引用原文作证据；
   - 忠实度：把答案拆成事实性说法，逐条判断能否在参考资料中找到依据，并引用资料原文作证据
     （思路同 RAGAS faithfulness = 有依据的说法数 / 说法总数）。
   分数由程序按逐条结果计算，而不是让模型直接给 1-5 总分：第一版实测中出现过“理由写着已答到、
   分数却扣分”的不一致。引用的证据必须真实出现在答案或资料中（忽略 Markdown 符号和空白后比对），
   否则该条不计为通过，防止裁判凭空声称。
4. 同时记录旧的关键词规则是否通过，便于对照两种评分口径的分歧。

限制：裁判模型本身也会出错，分歧题需要人工抽查；结果文件中保留了每条判定与证据。

用法（在项目根目录）：
    python -m evaluation.answer_eval
    python -m evaluation.answer_eval --judge-model qwen-plus --label ctx_v1 --limit 3
"""

import argparse
import json
import logging
import re
from datetime import datetime, timezone
from statistics import mean

from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_core.messages import HumanMessage, SystemMessage

from config.settings import settings
from dependencies import get_rag_service
from evaluation.retrieval_eval import (
    QUERY_CACHE_PATH,
    RESULTS_DIR,
    keyword_groups,
    load_cases,
)


JUDGE_SYSTEM_PROMPT = """You are a strict grader for a retrieval-augmented QA system over university course materials.
You receive a QUESTION, the REFERENCE CONTEXT that was given to the system, the system's ANSWER, and EXPECTED POINTS
(key facts a correct answer should contain; each point lists acceptable alternative wordings).

Do two separate checks and judge every item independently.

1. COVERAGE. For EACH expected point, decide whether the ANSWER covers it. Any listed wording, a translation
   into another language, or a clear paraphrase counts. Copy the exact span of the ANSWER that covers it
   into "evidence"; if there is no such span, set covered to false.

2. FAITHFULNESS. Split the ANSWER into its factual claims (skip greetings and restatements of the question).
   For each claim decide whether the REFERENCE CONTEXT supports it; a translation or paraphrase of the
   context counts as support. Copy the exact supporting span of the REFERENCE CONTEXT into "evidence";
   if there is no such span, set supported to false. If the ANSWER says the information was not found,
   treat that as one claim, supported only if the context really lacks it.

Return only JSON, no markdown:
{"points": [{"point": str, "covered": bool, "evidence": str}],
 "claims": [{"claim": str, "supported": bool, "evidence": str}],
 "reason": str}"""


def _normalize(text: str) -> str:
    """比对证据前去掉 Markdown 符号、列表符号与所有空白，避免 **加粗**、换行、公式符号导致误判。"""
    return re.sub(r"[\s*_`#>$|\\•·\-]+", "", text).lower()


def _evidence_fragments(evidence: str) -> list[str]:
    """裁判引用时常加 “Page 20:” 前缀、引号或用 … 省略中间内容；拆成片段后逐段比对。"""
    evidence = re.sub(r"(?i)\bpage\s*\d+\s*[:：]", "\n", evidence)
    parts = re.split(r"\.\.\.|…|\n", evidence)
    fragments = [_normalize(part.strip(" \"'“”‘’「」")) for part in parts]
    return [fragment for fragment in fragments if len(fragment) >= 4]


def _verified(item: dict, flag: str, source_norm: str) -> bool:
    """裁判声称成立，且引用的证据确实出现在被引用的文本中，才算通过。"""
    fragments = _evidence_fragments(item.get("evidence") or "")
    return (
        bool(item.get(flag))
        and bool(fragments)
        and all(fragment in source_norm for fragment in fragments)
    )


def judge(judge_model: ChatTongyi, question: str, context: str, answer: str, groups) -> dict:
    """裁判输出偶尔不是合法 JSON；此时重试一次，仍失败则记为 judge_error，不计入平均分。"""
    result = _judge_once(judge_model, question, context, answer, groups)
    if result.get("judge_error"):
        result = _judge_once(judge_model, question, context, answer, groups)
    return result


def _judge_once(judge_model: ChatTongyi, question: str, context: str, answer: str, groups) -> dict:
    expected = "\n".join(f"- {' / '.join(group)}" for group in groups)
    response = judge_model.invoke([
        SystemMessage(content=JUDGE_SYSTEM_PROMPT),
        HumanMessage(content=(
            f"QUESTION:\n{question}\n\nREFERENCE CONTEXT:\n{context}\n\n"
            f"ANSWER:\n{answer}\n\nEXPECTED POINTS:\n{expected}"
        )),
    ])
    text = response.content if isinstance(response.content, str) else str(response.content)
    match = re.search(r"\{.*\}", text, re.S)
    try:
        verdict = json.loads(match.group(0) if match else text)
        points = verdict["points"]
        claims = verdict["claims"]
        answer_norm, context_norm = _normalize(answer), _normalize(context)
        covered = [_verified(p, "covered", answer_norm) for p in points]
        # 期望关键词原样出现在答案中时，直接判为覆盖（确定性检查）；裁判负责意译与翻译的情况。
        # 实测中裁判偶尔把资料原文而非答案原文当作证据，这条检查可避免由此误判为“未覆盖”。
        if len(points) == len(groups):
            answer_lower = answer.lower()
            covered = [
                ok or any(term.lower() in answer_lower for term in group)
                for ok, group in zip(covered, groups)
            ]
        supported = [_verified(c, "supported", context_norm) for c in claims]
        return {
            "faithfulness": sum(supported) / len(claims) if claims else 1.0,
            "completeness": sum(covered) / len(points) if points else 1.0,
            "points": points,
            "claims": claims,
            "points_verified": covered,
            "claims_verified": supported,
            "missing_points": [p["point"] for p, ok in zip(points, covered) if not ok],
            "unsupported_claims": [c["claim"] for c, ok in zip(claims, supported) if not ok],
            "reason": verdict.get("reason", ""),
            "judge_error": None,
        }
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        return {"faithfulness": None, "completeness": None, "judge_error": f"{error}: {text[:200]}"}


def evaluate_case(rag_service, judge_model, case: dict, retrieval_query: str) -> dict:
    retrieval = rag_service.retrieve(case["question"], retrieval_query=retrieval_query)
    answer = rag_service.rag_chain.invoke(
        {"input": case["question"], "documents": retrieval.documents, "history": []}
    )
    context = "\n\n".join(document.page_content for document in retrieval.documents)
    groups = keyword_groups(case)
    keyword_pass = all(
        any(term.lower() in answer.lower() for term in group) for group in groups
    )
    sources = [document.metadata.get("source") for document in retrieval.documents]
    return {
        "id": case["id"],
        "question": case["question"],
        "answer": answer,
        "sources": sources,
        "source_hit": any(source in case.get("expected_sources", []) for source in sources),
        "keyword_rule_pass": keyword_pass,
        **judge(judge_model, case["question"], context, answer, groups),
    }


def summarize(results: list[dict]) -> dict:
    judged = [r for r in results if r.get("faithfulness") is not None]
    if not judged:
        return {"cases": len(results), "judged": 0}
    return {
        "cases": len(results),
        "judged": len(judged),
        "faithfulness_avg": round(mean(r["faithfulness"] for r in judged), 4),
        "fully_faithful_rate": round(mean(r["faithfulness"] == 1.0 for r in judged), 4),
        "point_coverage_avg": round(mean(r["completeness"] for r in judged), 4),
        "fully_complete_rate": round(mean(r["completeness"] == 1.0 for r in judged), 4),
        "keyword_rule_pass": round(mean(r["keyword_rule_pass"] for r in results), 4),
        "judge_vs_rule_disagree": sum(
            (r["completeness"] == 1.0) != r["keyword_rule_pass"] for r in judged
        ),
    }


def _fmt(value) -> str:
    return "None" if value is None else f"{value:.2f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--judge-model", default="qwen-plus")
    parser.add_argument("--label", default="answers")
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 题，用于冒烟测试")
    args = parser.parse_args()

    logging.disable(logging.WARNING)
    rag_service = get_rag_service()
    judge_model = ChatTongyi(
        model=args.judge_model, api_key=settings.dashscope_api_key, temperature=0.0
    )
    queries = json.loads(QUERY_CACHE_PATH.read_text(encoding="utf-8"))
    cases = load_cases()[:args.limit]

    results = []
    for index, case in enumerate(cases, start=1):
        result = evaluate_case(rag_service, judge_model, case, queries[case["question"]])
        results.append(result)
        print(
            f"[{index}/{len(cases)}] {case['id']}: faithfulness={_fmt(result.get('faithfulness'))} "
            f"completeness={_fmt(result.get('completeness'))} rule={result['keyword_rule_pass']}",
            flush=True,
        )

    report = {
        "label": args.label,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "generator_model": settings.chat_model_name,
        "judge_model": args.judge_model,
        "chroma_collection_name": settings.chroma_collection_name,
        "rerank_enabled": settings.rerank_enabled,
        "summary": summarize(results),
        "cases": results,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"answers_{args.label}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SUMMARY " + json.dumps(report["summary"], ensure_ascii=False))
    print(f"结果已写入 {out_path}")


if __name__ == "__main__":
    main()
