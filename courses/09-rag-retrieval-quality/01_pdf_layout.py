"""Lesson 01：PDF / 表格解析 —— 纯文本 vs 版面感知

真实 RAG 的第一道坎通常不是检索，而是解析：
- 纯文本提取会把标题、段落、表格拍平
- 表格里的数字一旦错位，后面的检索和回答都会错

本课用 reportlab 生成一份带标题、段落、表格的合成 PDF，
然后对比三种方式：
1. PyMuPDF 的纯文本提取
2. pymupdf4llm 的 Markdown/版面感知提取
3. pdfplumber 的表格提取

运行：
    uv run python 01_pdf_layout.py
"""

import json
from pathlib import Path

import fitz  # PyMuPDF
import pdfplumber
import pymupdf4llm
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE = BASE_DIR / "workspace" / "lesson01"
PDF_PATH = WORKSPACE / "sample_report.pdf"
STRUCTURED_PATH = WORKSPACE / "document.json"

TABLE_ROWS = [
    ["方法", "hit@1", "hit@4", "MRR"],
    ["BM25", "62.5%", "87.5%", "0.756"],
    ["Dense", "62.5%", "93.8%", "0.773"],
    ["Hybrid", "62.5%", "93.8%", "0.768"],
]


def build_pdf() -> None:
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleCN",
        parent=styles["Title"],
        fontName="STSong-Light",
        fontSize=20,
        leading=26,
    )
    heading_style = ParagraphStyle(
        "HeadingCN",
        parent=styles["Heading2"],
        fontName="STSong-Light",
        fontSize=14,
        leading=20,
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "BodyCN",
        parent=styles["BodyText"],
        fontName="STSong-Light",
        fontSize=10.5,
        leading=16,
    )

    story = [
        Paragraph("RAG 检索质量报告", title_style),
        Spacer(1, 6 * mm),
        Paragraph(
            "本报告比较 BM25、Dense 与 Hybrid 三种检索方案，"
            "并说明指标选择与更新策略。",
            body_style,
        ),
        Spacer(1, 4 * mm),
        Paragraph("方法对比", heading_style),
        Paragraph(
            "BM25 擅长精确匹配；Dense 擅长语义相似；"
            "Hybrid 用 RRF 融合两路排名。",
            body_style,
        ),
        Spacer(1, 3 * mm),
    ]

    table = Table(TABLE_ROWS, colWidths=[35 * mm, 25 * mm, 25 * mm, 25 * mm])
    table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), "STSong-Light"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef7")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.extend(
        [
            table,
            Spacer(1, 4 * mm),
            Paragraph("结论", heading_style),
            Paragraph(
                "Hybrid 的 MRR 不是最高，但 nDCG 与多跳覆盖率更好；"
                "选择指标要匹配下游用法。",
                body_style,
            ),
            Spacer(1, 4 * mm),
            Paragraph("更新策略", heading_style),
            Paragraph(
                "增量索引只重算变化分块；使用 content_hash 与版本化索引，"
                "通过别名原子切换。",
                body_style,
            ),
        ]
    )

    doc = SimpleDocTemplate(str(PDF_PATH), pagesize=A4)
    doc.build(story)


def naive_text() -> str:
    document = fitz.open(PDF_PATH)
    text = "\n".join(page.get_text("text") for page in document)
    document.close()
    return text


def layout_markdown() -> str:
    return pymupdf4llm.to_markdown(str(PDF_PATH))


def layout_headings() -> list[str]:
    headings = []
    document = fitz.open(PDF_PATH)
    for page in document:
        data = page.get_text("dict")
        for block in data.get("blocks", []):
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    if span.get("size", 0) >= 14:
                        text = span["text"].strip()
                        if text and text not in headings:
                            headings.append(text)
    document.close()
    return headings


def table_rows() -> list[list[str]]:
    rows = []
    with pdfplumber.open(PDF_PATH) as pdf:
        for page in pdf.pages:
            for table in page.extract_tables():
                for row in table:
                    rows.append([(cell or "").strip() for cell in row])
    return rows


def main() -> None:
    build_pdf()

    plain = naive_text()
    markdown = layout_markdown()
    headings = layout_headings()
    rows = table_rows()

    print("=" * 78)
    print("合成 PDF：", PDF_PATH)
    print("=" * 78)

    print("\n[1] PyMuPDF 纯文本（前 600 字符）")
    print("-" * 78)
    print(plain[:600])

    print("\n[2] pymupdf4llm 版面感知（前 900 字符）")
    print("-" * 78)
    print(markdown[:900])

    print("\n[3] 标题识别（按字号）")
    print("-" * 78)
    for heading in headings:
        print("  -", heading)

    print("\n[4] pdfplumber 表格提取")
    print("-" * 78)
    for row in rows:
        print("  ", row)

    plain_has_mrr = "0.768" in plain
    markdown_has_table = "|" in markdown and "BM25" in markdown
    table_ok = any("Hybrid" in row and "0.768" in row for row in rows)
    heading_ok = {"方法对比", "结论", "更新策略"}.issubset(set(headings))

    print("\n" + "=" * 78)
    print("对比")
    print("=" * 78)
    print(f"  纯文本包含 MRR 数值：{plain_has_mrr}")
    print(f"  Markdown 保留表格结构：{markdown_has_table}")
    print(f"  标题识别完整：{heading_ok}")
    print(f"  表格行提取正确：{table_ok}")

    structured = {
        "source": str(PDF_PATH),
        "headings": headings,
        "markdown": markdown,
        "tables": rows,
    }
    STRUCTURED_PATH.write_text(
        json.dumps(structured, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(
        "\n说明：\n"
        "1. 纯文本可能“碰巧”包含数字，但行列关系已经丢失；\n"
        "2. 版面感知解析保留标题、段落和表格结构，更适合分块与检索；\n"
        "3. 真实 PDF 还需要 OCR、阅读顺序、页眉页脚清理、跨页表格处理；\n"
        f"4. 结构化结果已保存到 {STRUCTURED_PATH.relative_to(BASE_DIR)}。"
    )


if __name__ == "__main__":
    main()
