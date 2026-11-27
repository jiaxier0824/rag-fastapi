from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # 百炼 API Key 仅从本地 .env 读取，不能提交到仓库。
    dashscope_api_key: str = ""

    # MySQL配置
    db_host: str = "127.0.0.1"
    db_port: int = 3306
    db_user: str = "root"
    db_password: str
    db_name: str = "rag_project"

    # 原始文件存储配置
    upload_dir: str = "./uploads"

    # Chroma向量数据库配置
    # rag_ctx_v1：切片带上下文标题的索引；旧的 "rag" collection 保留用于回退对照。
    # 切换到新 collection 后需先运行 rebuild_index.py，从 uploads 原文重建切片。
    chroma_collection_name: str = "rag_ctx_v1"
    chroma_persist_dir: str = "./chroma_db"

    # 聊天历史文件配置
    chat_history_dir: str = "./chat_history"

    # 文本切分配置
    chunk_size: int = 1000
    chunk_overlap: int = 100
    # 在每个切片正文前加“课程 周次 | 标题”上下文标题（contextual chunk header）。
    chunk_context_header: bool = True
    separators: list[str] = Field(
        default_factory=lambda: [
            "\n\n",
            "\n",
            ".",
            "!",
            "?",
            "。",
            "！",
            "？",
            " ",
            ""
        ]
    )

    # 检索与模型配置
    retrieval_top_k: int = 3
    # 两路初召回比最终给模型的 3 段上下文更宽，避免相关的相邻评估表格片段在融合前就被截断。
    retrieval_vector_top_k: int = 10
    retrieval_keyword_top_k: int = 10
    retrieval_rrf_k: int = 60
    retrieval_candidate_top_k: int = 6
    rerank_enabled: bool = False
    rerank_model_name: str = "qwen3-rerank"
    rerank_top_n: int = 3
    rerank_timeout_seconds: float = 10.0
    # 最终上下文的最高 rerank 分数低于该值时，标记 low_relevance，提醒用户“资料可能不相关”。
    # 校准（evaluation/calibrate_relevance.py）：有答案的 42 题最高分为 0.783~0.966，
    # 无答案的 7 题为 0.454~0.852。取 0.75 时能标出 4/7 道无答案题，且不误标有答案的题。
    rerank_low_relevance_threshold: float = 0.75
    citation_excerpt_chars: int = 160
    dashscope_workspace_id: str | None = None
    dashscope_region: str = "cn-beijing"
    observability_log_path: str = "./logs/rag_requests.jsonl"
    embedding_model_name: str = "text-embedding-v4"
    # 课程资料问答优先响应速度；复杂推理留给上游 Agent 按需处理。
    chat_model_name: str = "qwen-flash"
    # 课程事实问答应稳定复现同一份资料中的结论，而不是追求发散表达。
    chat_temperature: float = 0.0

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()
