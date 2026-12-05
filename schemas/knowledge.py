from pydantic import BaseModel, Field, ConfigDict

from datetime import datetime

class KnowledgeUploadResponse(BaseModel):
    file_id: str = Field(
        description="文件编号；用它轮询 GET /api/knowledge/files/{file_id} 查看处理进度"
    )

    filename: str = Field(
        description="上传的文件名"
    )

    status: str = Field(
        description="processing：已接收，正在后台处理；completed：已入库；failed：处理失败"
    )

    message: str = Field(
        description="知识库处理结果"
    )

class KnowledgeFileResponse(BaseModel):
    file_id: str
    filename: str
    content_type: str
    file_size: int
    status: str
    chunk_count: int
    error_message: str | None
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(
        from_attributes=True
    )


class KnowledgeFileListResponse(BaseModel):
    items: list[KnowledgeFileResponse]
    total: int


class KnowledgeDeleteResponse(BaseModel):
    file_id: str
    filename: str
    deleted_chunks: int
    message: str


class KnowledgeVersionResponse(BaseModel):
    version: str = Field(description="当前生效文件集合的哈希；任何上传完成、替换或删除都会改变它")
    file_count: int = Field(description="当前生效（completed）的文件数")
