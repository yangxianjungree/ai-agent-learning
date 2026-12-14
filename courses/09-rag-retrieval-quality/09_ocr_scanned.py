"""Lesson 09：扫描件 / 图片 OCR（macOS Vision）

真实文档里经常只有图片、没有文本层：
- 直接对扫描 PDF 做 PyMuPDF 文本提取，结果是空的；
- 需要先把页面渲染成图片，再做 OCR；
- OCR 能恢复文字和关键词，但表格行列结构、低质量/旋转会影响结果。

本课：
1. 用 reportlab 生成一份带标题、表格、中文的“原始 PDF”
2. 渲染成 PNG，并构造三张扫描件：清晰、旋转 3°、低分辨率+模糊
3. 用 Swift 调用 macOS Vision（zh-Hans + en-US）做 OCR
4. 比较关键词召回率、平均置信度，并说明 OCR 的局限

运行：
    uv run python 09_ocr_scanned.py

说明：
- 首次运行会用 swiftc 编译 vision_ocr.swift 到 workspace/lesson09/；
- Vision 是 macOS 内置能力，不依赖 tesseract / 云端 OCR；
- 其他平台可换成 tesseract、PaddleOCR、云 OCR 或 VLM。
"""

import json
import re
import subprocess
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image, ImageFilter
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
WORKSPACE = BASE_DIR / "workspace" / "lesson09"
SWIFT_SOURCE = BASE_DIR / "vision_ocr.swift"
OCR_BINARY = WORKSPACE / "vision_ocr"

TABLE_ROWS = [
    ["方法", "hit@4", "MRR"],
    ["BM25", "87.5%", "0.756"],
    ["Dense", "93.8%", "0.773"],
    ["Hybrid", "93.8%", "0.768"],
]

KEYWORDS = [
    "RAG",
    "检索质量报告",
    "BM25",
    "Dense",
    "Hybrid",
    "RRF",
    "0.768",
    "增量索引",
    "content_hash",
    "更新策略",
]


def build_source_pdf(path: Path) -> None:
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
        Spacer(1, 5 * mm),
        Paragraph(
            "本报告比较 BM25、Dense 与 Hybrid 三种检索方案，"
            "并说明更新策略。",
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
    table = Table(TABLE_ROWS, colWidths=[40 * mm, 30 * mm, 30 * mm])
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
            Paragraph("更新策略", heading_style),
            Paragraph(
                "增量索引只重算变化分块；使用 content_hash 与版本化索引，"
                "通过别名原子切换。",
                body_style,
            ),
        ]
    )
    doc = SimpleDocTemplate(str(path), pagesize=A4)
    doc.build(story)


def render_pdf_to_png(pdf_path: Path, png_path: Path, zoom: float = 2.0) -> None:
    document = fitz.open(pdf_path)
    page = document[0]
    pixmap = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
    pixmap.save(png_path)
    document.close()


def build_image_only_pdf(png_path: Path, pdf_path: Path) -> None:
    document = fitz.open()
    image_width, image_height = Image.open(png_path).size
    page = document.new_page(width=image_width * 0.5, height=image_height * 0.5)
    page.insert_image(page.rect, filename=str(png_path))
    document.save(pdf_path)
    document.close()


def ensure_ocr_binary() -> Path:
    if not OCR_BINARY.exists() or (
        SWIFT_SOURCE.stat().st_mtime > OCR_BINARY.stat().st_mtime
    ):
        subprocess.run(
            ["swiftc", "-O", "-o", str(OCR_BINARY), str(SWIFT_SOURCE)],
            check=True,
        )
    return OCR_BINARY


def ocr_image(binary: Path, image_path: Path) -> list[dict]:
    result = subprocess.run(
        [str(binary), str(image_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def normalize(text: str) -> str:
    return re.sub(r"\s+", "", text)


def keyword_coverage(text: str, keywords: list[str]) -> float:
    normalized = normalize(text).lower()
    return sum(
        normalize(keyword).lower() in normalized for keyword in keywords
    ) / len(keywords)


def main() -> None:
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    source_pdf = WORKSPACE / "source.pdf"
    clean_png = WORKSPACE / "scan_clean.png"
    scanned_pdf = WORKSPACE / "scan_image_only.pdf"
    build_source_pdf(source_pdf)
    render_pdf_to_png(source_pdf, clean_png, zoom=2.0)
    build_image_only_pdf(clean_png, scanned_pdf)

    image = Image.open(clean_png).convert("RGB")
    rotated = image.rotate(3.0, expand=True, fillcolor="white")
    rotated_path = WORKSPACE / "scan_rotated.png"
    rotated.save(rotated_path)

    small = image.resize(
        (int(image.width * 0.55), int(image.height * 0.55)),
        Image.Resampling.LANCZOS,
    ).filter(ImageFilter.GaussianBlur(0.8))
    blurred_path = WORKSPACE / "scan_lowres_blur.png"
    small.save(blurred_path)

    print("=" * 88)
    print("扫描件 / 图片 OCR")
    print("=" * 88)

    source_doc = fitz.open(source_pdf)
    source_text = source_doc[0].get_text("text")
    source_doc.close()
    scanned_doc = fitz.open(scanned_pdf)
    scanned_text = scanned_doc[0].get_text("text")
    scanned_doc.close()
    print(f"原始 PDF 文本层：{len(source_text.strip())} 字符")
    print(f"图片型扫描 PDF 文本层：{len(scanned_text.strip())} 字符（应为 0）")
    print("  → 扫描 PDF 直接用 text 提取拿不到内容，必须走 OCR/版面解析")

    binary = ensure_ocr_binary()
    variants = [
        ("clean_2x", clean_png),
        ("rotated_3deg", rotated_path),
        ("lowres_0.55x_blur", blurred_path),
    ]
    rows = []
    for name, image_path in variants:
        lines = ocr_image(binary, image_path)
        text = "\n".join(line["text"] for line in lines)
        confidence = (
            sum(line["confidence"] for line in lines) / len(lines)
            if lines
            else 0.0
        )
        coverage = keyword_coverage(text, KEYWORDS)
        rows.append(
            {
                "name": name,
                "lines": len(lines),
                "chars": len(text),
                "confidence": confidence,
                "coverage": coverage,
                "text": text,
            }
        )
        print(f"\n[{name}]")
        print(f"  行数={len(lines)} 字符={len(text)} "
              f"平均置信度={confidence:.2%} 关键词召回={coverage:.0%}")
        for line in lines:
            print(f"    ({line['confidence']:.2f}) {line['text']}")

    print("\n" + "=" * 88)
    print("汇总")
    print("=" * 88)
    print(f"{'变体':<22} {'行数':>6} {'字符':>6} {'平均置信度':>10} {'关键词召回':>10}")
    print("-" * 60)
    for row in rows:
        print(
            f"{row['name']:<22} {row['lines']:>6} {row['chars']:>6} "
            f"{row['confidence']:>9.1%} {row['coverage']:>9.0%}"
        )

    print(
        "\n说明：\n"
        "1. 扫描 PDF 没有文本层，普通 PyMuPDF 提取为空，必须先渲染成图片再 OCR；\n"
        "2. Vision OCR 能恢复标题、中文、数字和表格文字，但输出是“按行文本”；\n"
        "3. 表格行列关系在 OCR 中基本丢失，要用版面分析/表格结构识别补回；\n"
        "4. 旋转、低分辨率、模糊会降低置信度和关键词召回，生产要评估图像质量；\n"
        "5. OCR 结果要保留 bbox 与置信度，低置信度片段可进入人工复核；\n"
        "6. 复杂版面可评估 Docling / MinerU / Marker / PaddleOCR 等工具；\n"
        "7. 本课用 macOS 内置 Vision，不依赖云端 OCR。"
    )


if __name__ == "__main__":
    main()
