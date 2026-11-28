"""R1 引用溯源：页码推算、窗口页码、引用合并、低相关度判断、重排分数保留。"""

from unittest.mock import patch

import httpx
from langchain_core.documents import Document

from config.settings import settings
from knowledge_base import KnowledgeBaseService, chunk_page_ranges, page_metadata
from rag import _citations, _low_relevance
from services.reranker import RerankService
from stores.vector_store import _window_metadata


def test_page_ranges_follow_page_markers_across_chunks():
    chunks = [
        "# Title\n\n## Page 1\n\nintro\n\n## Page 2\n\nmore",
        "continued text without a marker",
        "## Page 3\n\nnew page\n\n## Page 4\n\nnext",
    ]
    assert chunk_page_ranges(chunks) == [(1, 2), (2, 2), (3, 4)]


def test_files_without_markers_have_no_pages():
    assert chunk_page_ranges(["plain", "text"]) == [(None, None), (None, None)]
    assert page_metadata((None, None)) == {}
    assert page_metadata((3, 5)) == {"page_start": 3, "page_end": 5}


def test_ingested_chunks_store_page_metadata(monkeypatch):
    recorded = {}

    class RecordingVectorStore:
        def add_texts(self, texts, metadatas):
            recorded["metadatas"] = metadatas
            return [str(index) for index in range(len(texts))]

    monkeypatch.setattr(settings, "chunk_size", 40)
    monkeypatch.setattr(settings, "chunk_overlap", 0)
    knowledge_base = KnowledgeBaseService(RecordingVectorStore())
    knowledge_base.add_texts("## Page 1\n\nalpha alpha alpha\n\n## Page 2\n\nbeta beta beta", "C_W_T.md")
    pages = [(m.get("page_start"), m.get("page_end")) for m in recorded["metadatas"]]
    # 第一个切片从第 1 页开始（它的末尾可能已经包含“## Page 2”标记，因此可能跨到第 2 页）。
    assert pages[0][0] == 1
    assert pages[-1][1] == 2
    assert all(start <= end for start, end in pages)


def test_merged_window_extends_page_end():
    meta = {"source": "a.md", "page_start": 3, "page_end": 3}
    window = "## Page 3\n\ntext\n## Page 4\n\nmore"
    assert _window_metadata(meta, window)["page_end"] == 4
    assert _window_metadata({"source": "a.md"}, window) == {"source": "a.md"}


def test_citations_keep_each_window_separately_and_merge_only_identical_ranges():
    documents = [
        Document(page_content="[C W | T]\n# Title\n## Page 3\n\nFirst part", metadata={"source": "a.md", "page_start": 3, "page_end": 3, "relevance_score": 0.4}),
        Document(page_content="Second part", metadata={"source": "a.md", "page_start": 5, "page_end": 6, "relevance_score": 0.9}),
        Document(page_content="Again page 3", metadata={"source": "a.md", "page_start": 3, "page_end": 3, "relevance_score": 0.7}),
        Document(page_content="Other", metadata={"source": "b.md"}),
    ]
    citations = _citations(documents)
    # 同一文件不同页码分开列出，不会变成“第 3-6 页”；页码相同的合并，分数取最高。
    assert citations == [
        {"filename": "a.md", "excerpt": "First part", "page_start": 3, "page_end": 3, "relevance_score": 0.7},
        {"filename": "a.md", "excerpt": "Second part", "page_start": 5, "page_end": 6, "relevance_score": 0.9},
        {"filename": "b.md", "excerpt": "Other"},
    ]


def test_low_relevance_uses_highest_score(monkeypatch):
    monkeypatch.setattr(settings, "rerank_low_relevance_threshold", 0.5)
    low = [Document(page_content="x", metadata={"relevance_score": 0.2}), Document(page_content="y", metadata={"relevance_score": 0.3})]
    mixed = [*low, Document(page_content="z", metadata={"relevance_score": 0.8})]
    assert _low_relevance(low) is True
    assert _low_relevance(mixed) is False
    assert _low_relevance([Document(page_content="x", metadata={})]) is None


class FakeRerankResponse:
    def raise_for_status(self):
        return None

    def json(self):
        return {"results": [{"index": 1, "relevance_score": 0.91}, {"index": 0, "relevance_score": 0.12}]}


def test_reranker_keeps_scores_without_mutating_candidates(monkeypatch):
    monkeypatch.setattr(settings, "rerank_enabled", True)
    monkeypatch.setattr(settings, "dashscope_api_key", "test-key")
    monkeypatch.setattr(settings, "dashscope_workspace_id", "ws")
    candidates = [
        Document(page_content="A", metadata={"source": "a.md"}),
        Document(page_content="B", metadata={"source": "b.md"}),
    ]
    with patch.object(httpx, "post", return_value=FakeRerankResponse()):
        ranked = RerankService().rerank(question="q", candidates=candidates)
    assert [(d.page_content, d.metadata["relevance_score"]) for d in ranked] == [("B", 0.91), ("A", 0.12)]
    assert "relevance_score" not in candidates[0].metadata
