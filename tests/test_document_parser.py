"""R2 PDF 解析：页标记、浏览器页眉清理、分栏检测、表格转 Markdown、扫描件与损坏文件报错。"""

import pytest

from document_parser import (
    PdfParseError,
    _clean_lines,
    _column_bounds,
    _table_markdown,
    pdf_to_markdown,
)


def make_pdf(pages: list[list[tuple[float, float, str]]]) -> bytes:
    """生成最小的 PDF：每页若干行文字 (x, y, text)，使用内置 Helvetica 字体。"""
    objects: list[str] = []
    page_ids = []
    font_id = 3 + 2 * len(pages)
    for index, lines in enumerate(pages):
        content = "".join(f"BT /F1 12 Tf {x} {y} Td ({text}) Tj ET\n" for x, y, text in lines)
        page_id, content_id = 3 + 2 * index, 4 + 2 * index
        page_ids.append(page_id)
        objects.append(
            f"{page_id} 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] "
            f"/Contents {content_id} 0 R /Resources << /Font << /F1 {font_id} 0 R >> >> >> endobj\n"
        )
        objects.append(
            f"{content_id} 0 obj << /Length {len(content)} >> stream\n{content}endstream endobj\n"
        )
    kids = " ".join(f"{page_id} 0 R" for page_id in page_ids)
    body = [
        "1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        f"2 0 obj << /Type /Pages /Kids [{kids}] /Count {len(pages)} >> endobj\n",
        *objects,
        f"{font_id} 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    out, offsets = "%PDF-1.4\n", []
    for obj in body:
        offsets.append(len(out.encode("latin-1")))
        out += obj
    xref = len(out.encode("latin-1"))
    out += f"xref\n0 {len(body) + 1}\n0000000000 65535 f \n"
    out += "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    out += f"trailer << /Size {len(body) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    return out.encode("latin-1")


def test_pdf_pages_get_page_markers_and_title():
    pdf = make_pdf([[(72, 700, "Intro to BM25")], [(72, 700, "Second page text")]])
    markdown = pdf_to_markdown(pdf, title="INFS7410_Week03_Lexical")
    assert markdown.startswith("# INFS7410 Week03 Lexical")
    assert "## Page 1\n\nIntro to BM25" in markdown
    assert "## Page 2\n\nSecond page text" in markdown


def test_two_column_page_is_read_column_by_column():
    left = [(40, 700 - 20 * i, f"left{i} alpha beta") for i in range(10)]
    right = [(330, 700 - 20 * i, f"right{i} gamma delta") for i in range(10)]
    pdf = make_pdf([[(40, 760, "A Title Spanning The Whole Width Of The Slide Page"), *left, *right]])
    text = pdf_to_markdown(pdf)
    # 逐栏阅读：左栏全部读完，才读右栏；而不是 left0 right0 left1 right1 交错。
    assert text.index("left9") < text.index("right0")
    assert "left0 alpha beta right0" not in text


def test_column_bounds_ignore_single_column_text():
    words = [{"x0": 40, "x1": 560, "top": 100 + 20 * i, "bottom": 112 + 20 * i} for i in range(20)]
    assert _column_bounds(words, 600, 90, 760) == [(0, 600)]


def test_browser_print_header_lines_are_removed():
    lines = _clean_lines(
        "2026/9/3 17:29 DECO6500-62313-7660 - Course profiles - The University of Queensland\n"
        "Assessment summary\n"
        "https://course-profiles.uq.edu.au/course-profiles/DECO6500-62313-7660#assessment 3/12\n"
        "Reading list at: https://uq.rl.talis.com/courses/infs7410.html"
    )
    # 只删除打印页眉页脚；正文里出现的网址（阅读书单等）保留。
    assert lines == ["Assessment summary", "Reading list at: https://uq.rl.talis.com/courses/infs7410.html"]


def test_bordered_table_becomes_markdown():
    rows = [["Category", "Assessment\ntask", "Weight"], ["Quiz", "Weekly quizzes", "10%"], [None, None, None]]
    assert _table_markdown(rows) == (
        "| Category | Assessment task | Weight |\n|"
        " --- | --- | --- |\n| Quiz | Weekly quizzes | 10% |"
    )
    assert _table_markdown([["only header", "row"]]) == ""  # 只有表头一行，不当作表格


def test_scanned_or_broken_pdf_raises_clear_error():
    with pytest.raises(PdfParseError, match="无法解析"):
        pdf_to_markdown(b"not a pdf")
    with pytest.raises(PdfParseError, match="OCR"):
        pdf_to_markdown(make_pdf([[]]))
