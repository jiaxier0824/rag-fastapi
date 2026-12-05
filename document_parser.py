"""PDF 解析：把课件 PDF 转成适合切分和检索的 Markdown。

旧的 Markdown 由通用工具逐行抽取文字，存在三个问题（见 docs/optimization-log.md 第 7 步）：
1. 有边框的表格被拆成“一格一行”，行列对应关系丢失；
2. 多栏排版的页面，各栏同一行的文字被拼在一起，阅读顺序被打乱；
3. 浏览器打印的页眉（时间、页面标题、网址）混入正文，形成噪声切片。

本模块逐页处理：
- 每页以 ``## Page N`` 开头，与旧格式一致，页码推算（chunk_page_ranges）照常可用；
- 有完整边框的表格（至少两行）转成 Markdown 表格，表格区域内的文字不再重复进入正文；
  只有表头带边框、数据行没有边框的表格（课程 Profile 的评估表就是这样）不做重建：
  按表头推测列边界的做法实测会丢列、误吞页脚，而 pdfplumber 的默认提取本来就让
  “同一行的单元格在同一行”，已经比旧版“一格一行”好；
- 正文按“分栏检测”逐栏阅读：排除最上面的标题行和页脚区，统计文字的水平覆盖，
  找出贯穿正文的竖向空白作为栏间隔；
- 删除浏览器打印的页眉页脚行。
"""

import io
import logging
import re
from pathlib import Path

import pdfplumber


# pdfminer 对部分字体会大量输出 FontBBox 警告，与解析结果无关。
logging.getLogger("pdfminer").setLevel(logging.ERROR)

_PRINT_HEADER = re.compile(
    r"^(\d{4}/\d{1,2}/\d{1,2}\s+\d{1,2}:\d{2}\s+.*Course profiles.*|https?://\S+\s*(\d+/\d+)?|\d+/\d+)$"
)
MIN_GUTTER_PT = 14       # 栏间空白的最小宽度
FOOTER_BAND_RATIO = 0.93  # 页面底部这部分视为页脚区，不参与分栏检测
MIN_WORDS_PER_COLUMN = 8 # 每栏至少要有这么多词，才认为是真正的分栏


def _table_markdown(rows: list[list[str | None]]) -> str:
    """把 pdfplumber 的表格转成 Markdown；单元格内换行合并为空格，去掉全空的行。"""
    cleaned = [
        [re.sub(r"\s+", " ", cell or "").strip().replace("|", "/") for cell in row]
        for row in rows
    ]
    cleaned = [row for row in cleaned if any(row)]
    if len(cleaned) < 2 or max(len(row) for row in cleaned) < 2:
        return ""
    width = max(len(row) for row in cleaned)
    cleaned = [row + [""] * (width - len(row)) for row in cleaned]
    header, *body = cleaned
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * width]
    lines += ["| " + " | ".join(row) + " |" for row in body]
    return "\n".join(lines)


def _column_bounds(
    words: list[dict], page_width: float, body_top: float, footer_top: float
) -> list[tuple[float, float]]:
    """根据正文区文字的水平覆盖找栏间隔，返回各栏的 (x0, x1)；检测不到分栏时返回整页一栏。"""
    body = [
        w for w in words
        if w["top"] >= body_top and w["bottom"] <= footer_top and (w["x1"] - w["x0"]) < page_width * 0.5
    ]
    if len(body) < MIN_WORDS_PER_COLUMN * 2:
        return [(0, page_width)]
    covered = [False] * (int(page_width) + 1)
    last = len(covered) - 1
    # PDF 中偶尔有文字坐标超出页面边界，统一截断到页面范围内。
    for word in body:
        for x in range(max(0, int(word["x0"])), min(int(word["x1"]), last) + 1):
            covered[x] = True
    left = max(0, int(min(w["x0"] for w in body)))
    right = min(last, int(max(w["x1"] for w in body)))
    gutters, start = [], None
    for x in range(left, right + 1):
        if not covered[x] and start is None:
            start = x
        elif covered[x] and start is not None:
            if x - start >= MIN_GUTTER_PT:
                gutters.append((start + x) / 2)
            start = None
    if not gutters:
        return [(0, page_width)]
    edges = [0, *gutters, page_width]
    columns = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]
    counts = [sum(1 for w in body if a <= (w["x0"] + w["x1"]) / 2 < b) for a, b in columns]
    if min(counts) < MIN_WORDS_PER_COLUMN:
        return [(0, page_width)]
    return columns


def _clean_lines(text: str) -> list[str]:
    return [line for line in (l.strip() for l in text.splitlines()) if line and not _PRINT_HEADER.match(line)]


def parse_page(page) -> str:
    # 只保留至少两行的表格：只有表头一行带边框的表格不当作表格处理（见模块说明）。
    tables = [t for t in page.find_tables() if _table_markdown(t.extract())]
    table_blocks = [_table_markdown(t.extract()) for t in tables]
    # 表格区域内的文字已经以表格形式输出，正文中排除，避免重复。
    def outside_tables(obj):
        x, y = (obj["x0"] + obj["x1"]) / 2, (obj["top"] + obj["bottom"]) / 2
        return not any(t.bbox[0] <= x <= t.bbox[2] and t.bbox[1] <= y <= t.bbox[3] for t in tables)

    text_page = page.filter(outside_tables) if tables else page
    words = text_page.extract_words()
    if not words:
        return "\n\n".join(table_blocks)
    # 标题区：最上面一行文字（幻灯片标题常常横跨整页，会盖住栏间空白）。
    top_line = min(w["top"] for w in words)
    body_top = max(w["bottom"] for w in words if w["top"] <= top_line + 4) + 2
    columns = _column_bounds(words, page.width, body_top, page.height * FOOTER_BAND_RATIO)
    if len(columns) == 1:
        lines = _clean_lines(text_page.extract_text() or "")
    else:
        # 多栏：先读标题区（横跨整页），再逐栏从上往下读。
        title = text_page.crop((0, 0, page.width, body_top)).extract_text() or ""
        lines = _clean_lines(title)
        for x0, x1 in columns:
            column_text = text_page.crop((x0, body_top, x1, page.height)).extract_text() or ""
            lines += [""] + _clean_lines(column_text)
    parts = ["\n".join(lines).strip(), *table_blocks]
    return "\n\n".join(part for part in parts if part)


class PdfParseError(ValueError):
    """PDF 无法解析，或没有可提取的文字（例如扫描件，需要 OCR）。"""


def check_pdf_readable(content: bytes) -> None:
    """上传时的快速检查：只打开 PDF、读取页数，不解析版面。打不开或没有页面时抛出 PdfParseError。

    完整解析放到后台任务里；这样损坏的文件仍能在上传接口里直接返回 400。
    """
    try:
        with pdfplumber.open(io.BytesIO(content)) as pdf:
            if not pdf.pages:
                raise PdfParseError("PDF 文件无法解析")
    except PdfParseError:
        raise
    except Exception as error:  # pdfminer 对损坏文件会抛出多种异常
        raise PdfParseError("PDF 文件无法解析") from error


def pdf_to_markdown(source: str | Path | bytes, title: str | None = None) -> str:
    """把一个 PDF 转成 Markdown：标题行，加每页一个 ``## Page N`` 段落。

    ``source`` 可以是文件路径，也可以是上传得到的字节内容。
    """
    if isinstance(source, bytes):
        opened, default_title = io.BytesIO(source), "document"
    else:
        opened, default_title = Path(source), Path(source).stem
    sections = [f"# {(title or default_title).replace('_', ' ')}"]
    try:
        pdf = pdfplumber.open(opened)
    except Exception as error:  # pdfminer 对损坏文件会抛出多种异常
        raise PdfParseError("PDF 文件无法解析") from error
    with pdf:
        for number, page in enumerate(pdf.pages, start=1):
            content = parse_page(page)
            sections.append(f"## Page {number}" + (f"\n\n{content}" if content else ""))
    if not any("\n\n" in section for section in sections[1:]):
        raise PdfParseError("PDF 中没有可提取的文字，可能是扫描件，需要先做 OCR")
    return "\n\n".join(sections) + "\n"
