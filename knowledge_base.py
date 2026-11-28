"""知识文本的切分与 Chroma 写入协调层。"""

import re
from datetime import datetime
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import settings
from stores.vector_store import VectorStoreService


def build_chunk_header(filename: str) -> str:
    """由文件名生成切片的上下文标题。

    规范化课件名 ``DECO6500_Week07_What_The_Evidence_Can_Tell_You.md`` 会变成
    ``[DECO6500 Week07 | What The Evidence Can Tell You]``；其他文件名退化为 ``[文件名]``。
    切片单独看时常缺少“属于哪门课、哪一周”，把标题写进正文后，向量和 BM25 都能利用它。
    """
    parts = Path(filename).stem.split("_")
    if len(parts) >= 3 and re.fullmatch(r"[A-Za-z]{3,4}\d{4}", parts[0]):
        return f"[{parts[0]} {parts[1]} | {' '.join(parts[2:])}]"
    return f"[{Path(filename).stem.replace('_', ' ')}]"


_PAGE_MARKER = re.compile(r"^#+\s*Page\s+(\d+)\s*$", re.I | re.M)


def chunk_page_ranges(chunks: list[str]) -> list[tuple[int | None, int | None]]:
    """按切片顺序推算每个切片覆盖的页码范围 (page_start, page_end)。

    课件由 PDF 转成 Markdown，每页以 ``## Page N`` 开头。切片若以页标记开头，起始页就是该页；
    否则起始页沿用上一个切片结束时所在的页。文件里没有页标记时返回 (None, None)。
    """
    ranges: list[tuple[int | None, int | None]] = []
    current: int | None = None
    for chunk in chunks:
        pages = [int(number) for number in _PAGE_MARKER.findall(chunk)]
        starts_with_marker = bool(pages) and _PAGE_MARKER.match(chunk.lstrip()) is not None
        start = pages[0] if starts_with_marker else (current if current is not None else (pages[0] if pages else None))
        if pages:
            current = pages[-1]
        ranges.append((start, current if current is not None else start))
    return ranges


def page_metadata(page_range: tuple[int | None, int | None]) -> dict[str, int]:
    """Chroma 的 metadata 不接受 None，没有页码时不写这两个字段。"""
    start, end = page_range
    return {} if start is None else {"page_start": start, "page_end": end}


class KnowledgeBaseService:
    """文本切分与向量知识库写入的协调层。

    它持有 VectorStoreService：自己负责“怎样切、附什么 metadata”，
    真正的 Chroma 写入和删除仍由 VectorStoreService 完成。
    """

    def __init__(
        self,
        vector_store_service: VectorStoreService
    ):
        """准备两种能力：文本切分器与已注入的向量库服务。"""

        # 保存同一个已注入的向量库服务对象，而不是在这里新建 Chroma。
        self.vector_store_service = vector_store_service

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=settings.separators,
            length_function=len
        )


    def split_text(self, data: str) -> list[str]:
        """按配置把完整文本拆成有重叠的 chunks，减少上下文在边界处断裂。"""
        return self.splitter.split_text(data)


    def add_texts(
        self,
        data: str,
        filename: str,
        file_id: str | None = None
    ) -> list[str]:
        """把一个完整文件的文本变为可检索的向量切片。

        此方法不保存原始文件，也不写 MySQL；它只处理“面向检索的知识”。返回值中的
        document_id 数量就是该文件的 chunk 数量，Service 会将其写回 MySQL 的 chunk_count。
        """
        # 一个文件只有一个 file_id；它的每个 chunk 都带上该 file_id，
        # 因而删除文件时可以从 Chroma 精确删除对应的全部 chunks。
        knowledge_chunks = self.split_text(data)
        # 在加标题之前推算页码：标题行不含页标记，但先算更直观。
        page_ranges = chunk_page_ranges(knowledge_chunks)
        # 先切分再加标题：切片边界与切片数不变，MySQL 中的 chunk_count 口径保持一致。
        # 2026-11 切片实验中，此做法使 42 题检索成功由 36 提升到 39，且未引入新失败。
        if settings.chunk_context_header:
            header = build_chunk_header(filename)
            knowledge_chunks = [f"{header}\n{chunk}" for chunk in knowledge_chunks]

        # metadata 会跟随每一个 chunk 保存。source 用于回答时标识来源，file_id 用于删除。
        metadata = {
            "source": filename,
            "create_time": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "operator": "jiaxier"
        }

        if file_id is not None:
            metadata["file_id"] = file_id

        # 向量化由 Chroma 根据 VectorStoreService 中的 embedding 自动完成。
        document_ids = self.vector_store_service.add_texts(
            texts=knowledge_chunks,
            # 顺序号让后续检索能恢复相邻切片，PDF 等非 Markdown 原件也适用。
            metadatas=[
                {**metadata, "chunk_index": index, **page_metadata(page_ranges[index])}
                for index, _ in enumerate(knowledge_chunks)
            ]
        )

        return document_ids


    def delete_by_file_id(
        self,
        file_id: str
    ) -> int:
        return (
            self.vector_store_service.delete_by_file_id(
                file_id
            )
        )
