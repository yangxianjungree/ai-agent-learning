"""Lesson 03：多模态 RAG —— caption/OCR 先行的轻量方案

真正的视觉检索可以用 CLIP / ColPali 直接编码图像；
本课不下载视觉模型，演示一条工程上常见的轻量链路：

1. 图像先转成 caption + OCR 文本（这里从 SVG 的 <text> 提取）
2. 用文本检索找图
3. 把 caption/OCR 交给 LLM 回答

对比：
- Caption only：只用人工 caption
- Caption + OCR：caption + 图中文字 + 元数据

指标：来源命中、答案关键词正确率。

运行：
    uv run python 03_multimodal_caption_rag.py
"""

from domain_utils import chat, load_image_records
from rag_common import BM25, tokenize

TOP_K = 1

CASES = [
    {
        "question": "哪张图展示了 RAG 的四个步骤？",
        "image_id": "rag_flow",
        "keywords": ["RAG", "流程"],
    },
    {
        "question": "预算图中 Q4 的数值是多少？",
        "image_id": "budget_chart",
        "keywords": ["210"],
    },
    {
        "question": "架构图中，检索层下面紧挨着的是哪一层？",
        "image_id": "architecture",
        "keywords": ["生成层"],
    },
    {
        "question": "预算图 Q2 比 Q1 多多少？",
        "image_id": "budget_chart",
        "keywords": ["30"],
    },
]


def record_text(record: dict, include_ocr: bool) -> str:
    parts = [record["caption"]]
    if include_ocr:
        parts.extend([record["ocr_text"], record["id"], record["path"]])
    return "\n".join(parts)


def retrieve(
    records: list[dict], question: str, include_ocr: bool
) -> tuple[dict, list[tuple[float, int]]]:
    bm25 = BM25(
        [tokenize(record_text(record, include_ocr)) for record in records]
    )
    ranked = bm25.top_k(question, TOP_K)
    return records[ranked[0][1]], ranked


def answer(question: str, record: dict, include_ocr: bool) -> str:
    context = record_text(record, include_ocr)
    return chat(
        [
            {
                "role": "system",
                "content": "你是多模态文档问答助手，只根据图像文本回答。 /no_think",
            },
            {
                "role": "user",
                "content": (
                    f"图像：{record['id']}\n"
                    f"文本：\n{context}\n\n"
                    f"问题：{question}\n"
                    "请直接回答用户问题，不要只重复图像 id；"
                    "问哪张图时，给出图像 id 和图中内容；数值题保留数字。"
                ),
            },
        ],
        temperature=0.0,
        max_tokens=200,
    )


def keyword_hit(text: str, keywords: list[str]) -> float:
    normalized = text.replace(" ", "").lower()
    return sum(
        keyword.replace(" ", "").lower() in normalized
        for keyword in keywords
    ) / len(keywords)


def main() -> None:
    records = load_image_records()

    print("=" * 84)
    print("图像记录")
    print("=" * 84)
    for record in records:
        print(f"\n[{record['id']}] {record['path']}")
        print(f"  caption：{record['caption']}")
        print(f"  OCR：{record['ocr_text']}")

    strategies = [
        ("Caption only", False),
        ("Caption + OCR", True),
    ]

    summary = {}
    for name, include_ocr in strategies:
        source_hits = 0
        answer_hits = 0
        rows = []

        for case in CASES:
            record, _ = retrieve(records, case["question"], include_ocr)
            source_hit = record["id"] == case["image_id"]
            response = answer(case["question"], record, include_ocr)
            answer_hit = keyword_hit(response, case["keywords"]) >= 1.0
            source_hits += source_hit
            answer_hits += answer_hit
            rows.append(
                {
                    "question": case["question"],
                    "record": record["id"],
                    "source_hit": source_hit,
                    "answer": response,
                    "answer_hit": answer_hit,
                }
            )

        summary[name] = {
            "source": source_hits / len(CASES),
            "answer": answer_hits / len(CASES),
            "rows": rows,
        }

    print("\n" + "=" * 84)
    print("结果对比")
    print("=" * 84)
    print(f"{'策略':<18} {'来源命中':>8} {'答案正确':>8}")
    print("-" * 38)
    for name, _ in strategies:
        print(
            f"{name:<18} {summary[name]['source']:>7.0%} "
            f"{summary[name]['answer']:>7.0%}"
        )

    for name, _ in strategies:
        print(f"\n{name} 明细：")
        for row in summary[name]["rows"]:
            print(
                f"  问题：{row['question']}\n"
                f"    检索到：{row['record']}  "
                f"来源命中={row['source_hit']}  "
                f"答案正确={row['answer_hit']}\n"
                f"    答案：{row['answer'][:160]}"
            )

    print(
        "\n说明：\n"
        "1. Caption-only 能找对图，但图里的数值/顺序可能不在 caption 里；\n"
        "2. 把 OCR 文本加入索引和上下文，才能回答“Q4 是多少”这类问题；\n"
        "3. 本课从 SVG 提取文字模拟 OCR；真实扫描件还需要 OCR 质量评估；\n"
        "4. OCR 文本丢失坐标和版面，"
        "“检索层下面”这类空间问题仍可能答错，需要 layout-aware 解析或视觉模型；\n"
        "5. 更彻底的方案是 CLIP/ColPali 直接编码图像，但存储和延迟更高；\n"
        "6. 多模态 RAG 也要做权限、PII、图像注入和删除合规。"
    )


if __name__ == "__main__":
    main()
