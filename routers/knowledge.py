"""知识文件相关 HTTP 接口。

Router 的边界是 HTTP：接收 multipart 文件、校验参数、把 Service 结果转换为响应 Schema。
它不直接操作 MySQL、文件系统或 Chroma，避免接口层长成难维护的业务脚本。
"""

import asyncio
from pathlib import Path

from document_parser import PdfParseError, check_pdf_readable
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Query,
    Response,
    UploadFile
)
from sqlalchemy.ext.asyncio import AsyncSession

from config.database import get_db
from dependencies import get_knowledge_file_service
from schemas.knowledge import (
    KnowledgeDeleteResponse,
    KnowledgeFileListResponse,
    KnowledgeFileResponse,
    KnowledgeUploadResponse,
    KnowledgeVersionResponse
)
from services.knowledge_file import (
    KnowledgeFileService
)


router = APIRouter(
    prefix="/api/knowledge",
    tags=["知识文件管理"]
)


@router.post(
    "/upload",
    response_model=KnowledgeUploadResponse,
    status_code=202
)
async def upload_knowledge(
    background_tasks: BackgroundTasks,
    response: Response,
    file: UploadFile = File(...),
    service: KnowledgeFileService = Depends(
        get_knowledge_file_service
    ),
    db: AsyncSession = Depends(get_db)
) -> KnowledgeUploadResponse:
    """接收 txt/md/pdf 文件：快速校验并登记后立即返回 202，解析和入库在后台完成。

    同名文件再次上传（内容不同）会作为新版本入库，新版本成功后再下线旧版本。
    """
    filename = file.filename or "unknown.txt"

    if not filename.lower().endswith((
        ".txt",
        ".md",
        ".pdf",
    )):
        raise HTTPException(
            status_code=400,
            detail="目前只支持txt、md和pdf文件"
        )

    content_bytes = await file.read()

    if not content_bytes:
        raise HTTPException(
            status_code=400,
            detail="上传的文件不能为空"
        )

    # 只做很快的校验，错误仍在接口里直接返回 400；完整的 PDF 版面解析放到后台任务。
    if filename.lower().endswith(".pdf"):
        try:
            await asyncio.to_thread(check_pdf_readable, content_bytes)
        except PdfParseError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
    else:
        try:
            content_bytes.decode("utf-8")
        except UnicodeDecodeError as error:
            raise HTTPException(
                status_code=400,
                detail="文件必须使用UTF-8编码"
            ) from error

    file_record, accepted = await service.submit_upload(
        db=db,
        filename=filename,
        content_type=(
            file.content_type or "text/plain"
        ),
        content_bytes=content_bytes,
    )

    if accepted:
        # BackgroundTasks 在响应发出之后、在同一进程里执行 process_upload。
        background_tasks.add_task(service.process_upload, file_record.file_id)
        message = "文件已接收，正在后台解析并写入知识库"
    else:
        response.status_code = 200
        message = (
            "相同内容的文件已经存在，本次跳过"
            if file_record.status == "completed"
            else "相同内容的文件正在处理，无需重复上传"
        )

    return KnowledgeUploadResponse(
        file_id=file_record.file_id,
        filename=file_record.filename,
        status=file_record.status,
        message=message
    )


@router.get(
    "/files/{file_id}",
    response_model=KnowledgeFileResponse
)
async def get_knowledge_file(
    file_id: str,
    service: KnowledgeFileService = Depends(
        get_knowledge_file_service
    ),
    db: AsyncSession = Depends(get_db)
) -> KnowledgeFileResponse:
    """查询一份文件的处理状态，前端上传后按 file_id 轮询。"""
    file_record = await service.get_file(db=db, file_id=file_id)
    if file_record is None:
        raise HTTPException(status_code=404, detail="知识文件不存在")
    return KnowledgeFileResponse.model_validate(file_record)


@router.get(
    "/version",
    response_model=KnowledgeVersionResponse
)
async def get_knowledge_version(
    service: KnowledgeFileService = Depends(
        get_knowledge_file_service
    ),
    db: AsyncSession = Depends(get_db)
) -> KnowledgeVersionResponse:
    """知识库版本号。Agent 把它放进 RAG 结果缓存的 key，资料变更后旧缓存不再命中。"""
    version, file_count = await service.knowledge_version(db=db)
    return KnowledgeVersionResponse(version=version, file_count=file_count)


@router.get(
    "/files",
    response_model=KnowledgeFileListResponse
)
async def get_knowledge_files(
    page: int = Query(
        default=1,
        ge=1,
        description="页码"
    ),
    page_size: int = Query(
        default=20,
        ge=1,
        le=100,
        description="每页数量"
    ),
    service: KnowledgeFileService = Depends(
        get_knowledge_file_service
    ),
    db: AsyncSession = Depends(get_db)
) -> KnowledgeFileListResponse:
    """分页读取已管理的知识文件，不读取 Chroma 中的具体切片。"""
    # page 是页面编号；offset 才是 SQL 中应跳过的“记录条数”。
    offset = (page - 1) * page_size

    file_records, total = (
        await service.list_files(
            db=db,
            offset=offset,
            limit=page_size
        )
    )

    return KnowledgeFileListResponse(
        items=file_records,
        total=total
    )


@router.delete(
    "/files/{file_id}",
    response_model=KnowledgeDeleteResponse
)
async def delete_knowledge_file(
    file_id: str,
    service: KnowledgeFileService = Depends(
        get_knowledge_file_service
    ),
    db: AsyncSession = Depends(get_db)
) -> KnowledgeDeleteResponse:
    """按 file_id 删除原始文件、MySQL 管理记录与 Chroma 切片。"""
    # file_id 是三个存储位置的关联键：MySQL 记录、本地文件名、Chroma metadata。
    file_record, deleted_chunks = (
        await service.delete_file(
            db=db,
            file_id=file_id
        )
    )

    if file_record is None:
        raise HTTPException(
            status_code=404,
            detail="知识文件不存在"
        )

    return KnowledgeDeleteResponse(
        file_id=file_record.file_id,
        filename=file_record.filename,
        deleted_chunks=deleted_chunks,
        message="知识文件删除成功"
    )
