from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(
        min_length=1,
        description="用户问题"
    )

    session_id: str = Field(
        default="user_001",
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9_-]+$",
        description="用户会话编号"
    )

    use_history: bool = Field(
        default=True,
        description="是否启用 RAG 自身的会话历史；Agent 调用时关闭"
    )


class SourceReference(BaseModel):
    filename: str = Field(
        description="本次回答使用的知识库来源文件名"
    )
    page_start: int | None = Field(default=None, description="引用内容的起始页码")
    page_end: int | None = Field(default=None, description="引用内容的结束页码")
    relevance_score: float | None = Field(default=None, description="rerank 相关度分数，0 到 1")
    excerpt: str | None = Field(default=None, description="引用内容的正文摘录，便于核对")


class ChatResponse(BaseModel):
    answer: str = Field(
        description="AI生成的回答"
    )
    session_id: str = Field(
        description="用户会话编号"
    )
    trace_id: str = Field(
        description="本次请求的唯一调用链编号，用于日志排查"
    )
    sources: list[SourceReference] = Field(
        default_factory=list,
        description="本次回答使用的知识库来源"
    )
    low_relevance: bool | None = Field(
        default=None,
        description="最高相关度低于阈值时为 true，提示资料可能不相关；未启用 rerank 时为空",
    )
    token_usage: dict | None = Field(
        default=None,
        description="本次问答内部模型调用的 token（检索词翻译 + 答案生成）：model、calls、input_tokens、output_tokens",
    )
