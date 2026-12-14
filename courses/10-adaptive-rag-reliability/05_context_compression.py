"""Lesson 05：上下文压缩 —— 少放一点，但别把答案删掉

检索 top-6 后，上下文里往往有很多与问题无关的句子。
本课实现一个抽取式压缩：
1. 把每个块拆成句子
2. 用 query embedding 给句子打分
3. 每个块保留最相关的 3 句（可调预算）

对比：
- Full：完整块
- Compressed：句级抽取压缩

指标：上下文字符数、压缩率、gold 文本是否保留、答案关键词覆盖。

运行：
    uv run python 05_context_compression.py
"""

import numpy as np

from course_utils import build_hybrid_search, chat, format_context
from dense_retrieval import (
    QUERY_INSTRUCTION,
    build_or_load_index,
    embed_texts,
)
from rag_common import load_chunks, split_sentences

TOP_K = 6
SENTENCES_PER_CHUNK = 3

CASES = [
    {
        "question": "上下文太长会带来什么问题？截断和摘要各有什么缺点？",
        "gold": "早期信息会被直接丢弃",
        "keywords": ["截断", "早期信息", "摘要"],
    },
    {
        "question": "混合检索里的 RRF 怎么计算？",
        "gold": "1/(k + rank)",
        "keywords": ["k+rank", "60"],
    },
    {
        "question": "什么时候应该用 RAG，什么时候用微调？",
        "gold": "知识频繁变化",
        "keywords": ["知识频繁变化", "引用", "微调"],
    },
]

SYSTEM = "你是严谨的文档问答助手，只依据资料回答并标注引用。 /no_think"


def compress_context(
    indices: list[int],
    chunks: list[dict],
    query_vector: np.ndarray,
) -> tuple[str, int]:
    parts = []
    removed = 0
    for rank, index in enumerate(indices, 1):
        chunk = chunks[index]
        sentences = [
            sentence
            for sentence in split_sentences(chunk["text"])
            if len(sentence.strip()) >= 4
        ]
        if not sentences:
            continue

        sentence_vectors = embed_texts(sentences)
        scores = sentence_vectors @ query_vector
        order = np.argsort(-scores)[:SENTENCES_PER_CHUNK]
        selected = [sentences[i] for i in sorted(order)]
        removed += len(sentences) - len(selected)
        parts.append(
            f"[{rank}] 来源：{chunk['source']}（{chunk['heading']}）\n"
            + " ".join(selected)
        )

    return "\n\n".join(parts), removed


def answer(question: str, context: str) -> str:
    return chat(
        [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": (
                    f"资料：\n{context}\n\n问题：{question}\n\n"
                    "请只根据资料回答，并在结论后用 [编号] 标注引用。"
                ),
            },
        ],
        temperature=0.0,
        max_tokens=450,
    )


def keyword_coverage(text: str, keywords: list[str]) -> float:
    normalized = text.replace(" ", "").lower()
    matched = sum(
        keyword.replace(" ", "").lower() in normalized for keyword in keywords
    )
    return matched / len(keywords)


def main() -> None:
    chunks = load_chunks()
    vectors = build_or_load_index(chunks)
    search = build_hybrid_search(chunks, vectors)

    rows = []
    for case in CASES:
        question = case["question"]
        query_vector = embed_texts([QUERY_INSTRUCTION + question])[0]
        indices = search(question, TOP_K)

        full_context = format_context(chunks, indices)
        compressed_context, removed_sentences = compress_context(
            indices, chunks, query_vector
        )

        full_answer = answer(question, full_context)
        compressed_answer = answer(question, compressed_context)

        rows.append(
            {
                "question": question,
                "indices": indices,
                "full_context": full_context,
                "compressed_context": compressed_context,
                "full_chars": len(full_context),
                "compressed_chars": len(compressed_context),
                "removed_sentences": removed_sentences,
                "gold_retained": case["gold"] in compressed_context,
                "full_coverage": keyword_coverage(
                    full_answer, case["keywords"]
                ),
                "compressed_coverage": keyword_coverage(
                    compressed_answer, case["keywords"]
                ),
                "full_answer": full_answer,
                "compressed_answer": compressed_answer,
            }
        )

        print("\n" + "=" * 84)
        print("问题：", question)
        print("=" * 84)
        print(
            f"完整上下文 {len(full_context)} 字符 -> "
            f"压缩后 {len(compressed_context)} 字符，"
            f"移除 {removed_sentences} 句"
        )
        print(f"gold 是否保留：{rows[-1]['gold_retained']}")
        print(
            f"答案关键词覆盖：完整={rows[-1]['full_coverage']:.0%} "
            f"压缩={rows[-1]['compressed_coverage']:.0%}"
        )
        print(f"\n压缩后上下文（前 500 字符）：\n{compressed_context[:500]}")

    print("\n" + "=" * 84)
    print("汇总")
    print("=" * 84)
    print(
        f"{'问题':<32} {'完整字符':>8} {'压缩字符':>8} "
        f"{'压缩率':>7} {'gold':>6} {'答案覆盖':>8}"
    )
    print("-" * 76)
    for row in rows:
        question = row["question"]
        if len(question) > 28:
            question = question[:28] + "…"
        ratio = 1 - row["compressed_chars"] / row["full_chars"]
        print(
            f"{question:<32} {row['full_chars']:>8} "
            f"{row['compressed_chars']:>8} {ratio:>6.0%} "
            f"{'是' if row['gold_retained'] else '否':>6} "
            f"{row['compressed_coverage']:>7.0%}"
        )

    average_ratio = sum(
        1 - row["compressed_chars"] / row["full_chars"] for row in rows
    ) / len(rows)
    gold_retention = sum(row["gold_retained"] for row in rows) / len(rows)
    compressed_average = sum(
        row["compressed_coverage"] for row in rows
    ) / len(rows)
    print("-" * 76)
    print(
        f"{'平均':<32} {'':>8} {'':>8} {average_ratio:>6.0%} "
        f"{gold_retention:>5.0%} {compressed_average:>7.0%}"
    )

    print(
        "\n说明：\n"
        "1. 抽取式压缩便宜、可控，适合先做第一层上下文裁剪；\n"
        "2. 本课每块 top-3：压缩 11%，gold 保留 100%，答案覆盖 100%；"
        "改成 top-2 时压缩率升到 28%，但 RRF 公式句被删，"
        "答案覆盖降到 67%；\n"
        "3. 压缩率不是越高越好，要结合答案正确率和引用完整性；\n"
        "4. 更激进的摘要压缩会引入模型调用和事实失真风险；\n"
        "5. 生产可按 token 预算动态选择保留句数，并保留原始块用于引用。"
    )


if __name__ == "__main__":
    main()
