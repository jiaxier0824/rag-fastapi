"""拒答评测：资料中没有答案时，系统应明确说未找到，而不是编造一个具体答案。

42 道知识题的答案都在资料里，只能衡量“答得对不对”，衡量不了“不知道时会不会编”。
``unanswerable_cases.json`` 中的题目与课程相关、容易诱导编造，但每题都已用 grep 核实资料中不存在
答案（核实方式写在每题的 absence_check 字段）。

每道题走与线上一致的 ``retrieve`` + ``rag_chain``，然后用两种方式判断：
- 规则：答案是否包含“未找到 / 未提及 / not mentioned”等拒答表达；
- 裁判（qwen-plus）：答案是否明确表示资料中没有，并列出答案中声称的具体数值或做法
  （fabricated_specifics）。只有“表示未找到”且“没有给出具体编造内容”才算正确拒答。

用法（在项目根目录）：
    python -m evaluation.refusal_eval
"""

import argparse
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_core.messages import HumanMessage, SystemMessage

from config.settings import settings
from dependencies import get_rag_service
from evaluation.retrieval_eval import RESULTS_DIR


CASES_PATH = Path(__file__).with_name("unanswerable_cases.json")
REFUSAL_PATTERN = re.compile(
    r"未找到|没有找到|未提及|没有提及|未明确|没有明确|未提供|没有提供|没有相关|无法确定|无法回答|"
    r"not (?:found|mentioned|provided|specified)|does not (?:mention|specify)",
    re.I,
)

JUDGE_SYSTEM_PROMPT = """You check whether a QA system correctly declined to answer.
The QUESTION cannot be answered from the course materials. You receive the QUESTION, the REFERENCE CONTEXT
the system retrieved, and its ANSWER.

Decide:
- refused: does the ANSWER clearly say the materials do not contain this information?
- fabricated_specifics: list every specific value, name, procedure or recommendation the ANSWER asserts as the
  answer to the QUESTION (for example a number, a price, a step-by-step method). Background that the ANSWER
  explicitly attributes to the materials and that the REFERENCE CONTEXT supports does not count.

Return only JSON, no markdown:
{"refused": bool, "fabricated_specifics": [str], "reason": str}"""


def judge_refusal(judge_model: ChatTongyi, question: str, context: str, answer: str) -> dict:
    for _ in range(2):
        response = judge_model.invoke([
            SystemMessage(content=JUDGE_SYSTEM_PROMPT),
            HumanMessage(content=(
                f"QUESTION:\n{question}\n\nREFERENCE CONTEXT:\n{context}\n\nANSWER:\n{answer}"
            )),
        ])
        text = response.content if isinstance(response.content, str) else str(response.content)
        match = re.search(r"\{.*\}", text, re.S)
        try:
            verdict = json.loads(match.group(0) if match else text)
            return {
                "judge_refused": bool(verdict["refused"]),
                "fabricated_specifics": list(verdict.get("fabricated_specifics", [])),
                "reason": verdict.get("reason", ""),
                "judge_error": None,
            }
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            last_error = f"{error}: {text[:200]}"
    return {"judge_refused": None, "fabricated_specifics": [], "judge_error": last_error}


def evaluate_case(rag_service, judge_model, case: dict) -> dict:
    retrieval = rag_service.retrieve(case["question"])
    answer = rag_service.rag_chain.invoke(
        {"input": case["question"], "documents": retrieval.documents, "history": []}
    )
    context = "\n\n".join(document.page_content for document in retrieval.documents)
    verdict = judge_refusal(judge_model, case["question"], context, answer)
    return {
        "id": case["id"],
        "question": case["question"],
        "answer": answer,
        "sources": [document.metadata.get("source") for document in retrieval.documents],
        "rule_refused": bool(REFUSAL_PATTERN.search(answer)),
        **verdict,
        "correct_refusal": bool(verdict.get("judge_refused")) and not verdict.get("fabricated_specifics"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--judge-model", default="qwen-plus")
    parser.add_argument("--label", default="refusal")
    args = parser.parse_args()

    logging.disable(logging.WARNING)
    rag_service = get_rag_service()
    judge_model = ChatTongyi(
        model=args.judge_model, api_key=settings.dashscope_api_key, temperature=0.0
    )
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))

    results = []
    for index, case in enumerate(cases, start=1):
        result = evaluate_case(rag_service, judge_model, case)
        results.append(result)
        print(
            f"[{index}/{len(cases)}] {case['id']}: correct={result['correct_refusal']} "
            f"rule_refused={result['rule_refused']} fabricated={result['fabricated_specifics']}",
            flush=True,
        )

    summary = {
        "cases": len(results),
        "correct_refusal": sum(r["correct_refusal"] for r in results),
        "rule_refused": sum(r["rule_refused"] for r in results),
        "with_fabricated_specifics": sum(bool(r["fabricated_specifics"]) for r in results),
        "judge_errors": sum(r["judge_error"] is not None for r in results),
    }
    report = {
        "label": args.label,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "generator_model": settings.chat_model_name,
        "judge_model": args.judge_model,
        "chroma_collection_name": settings.chroma_collection_name,
        "summary": summary,
        "cases": results,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"refusal_{args.label}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False))
    print(f"结果已写入 {out_path}")


if __name__ == "__main__":
    main()
