"""本地 JSONL 请求日志：用于性能分析与检索结果追溯。"""

import json
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler


class RequestTraceLogger:
    """每个请求写一行 JSON，避免记录回答正文、API Key 等敏感内容。"""

    def __init__(self, log_path: str):
        self.log_path = Path(log_path)

    def write(self, event: dict) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        enriched_event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **event,
        }
        with self.log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(enriched_event, ensure_ascii=False) + "\n")


class TokenUsageCollector(BaseCallbackHandler):
    """累计一次问答中所有模型调用的 token（检索词翻译 + 答案生成）。

    作为 LangChain callback 传给模型调用；通义把用量放在 ``generation_info["token_usage"]``。
    只做内存累加，``run_inline`` 让它直接在调用线程里执行。
    """

    run_inline = True

    def __init__(self):
        self.input_tokens = 0
        self.output_tokens = 0
        self.calls = 0

    def on_llm_end(self, response, **kwargs) -> None:
        self.calls += 1
        try:
            generation = response.generations[0][0]
        except (AttributeError, IndexError, TypeError):
            return
        usage = (getattr(generation, "generation_info", None) or {}).get("token_usage") or {}
        self.input_tokens += int(usage.get("input_tokens") or 0)
        self.output_tokens += int(usage.get("output_tokens") or 0)

    def summary(self, model: str) -> dict[str, object]:
        return {
            "model": model,
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }
