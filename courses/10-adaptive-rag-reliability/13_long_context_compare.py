"""Lesson 13：长上下文处理 —— Full / Truncation / 压缩 / RAG

构造一个约 12 个分块的长上下文，把目标分块放在末尾：
1. Full：全部 12 个分块
2. Truncation：只保留前 1200 字符
3. Compression：句级 embedding 打分，保留 top 句到 1200 字符预算
4. RAG：Hybrid top-4

在 2 条问题上比较答案关键词覆盖和上下文长度。

运行：
    uv run python 13_long_context_compare.py
"""

import numpy as np

from course_utils import build_hybrid_search, chat, format_context
from dense_retrieval import (
    QUERY_INSTRUCTION,
    build_or_load_index,
    embed_texts,
)
from rag_common import load_chunks, split_sentences

FULL_CHUNKS = 30
TRUNCATE_CHARS = 1200
COMPRESS_CHARS = 1200
RAG_K = 4

CASES = [
    {
        "query": "混合检索里的 RRF 怎么计算？",
        "source": "09-hybrid-search.md",
        "keywords": ["k+rank", "60"],
    },
    {
        "query": "给 Agent 文件权限时应该做哪些安全措施？",
        "source": "14-safety.md",
        "keywords": ["最小权限", "沙箱"],
    },
]

SYSTEM = "你是文档问答助手，只根据资料回答。 /no_think"


def build_long_context(chunks: list[dict], target_source: str) -> tuple[list[dict], str]:
    target_indices = [
        index
        for index, chunk in enumerate(chunks)
        if chunk["source"] == target_source
    ]
    target_set = set(target_indices)
    others = [
        index for index in range(len(chunks)) if index not in target_set
    ]
    selected_indices = (
        others[: FULL_CHUNKS - len(target_indices)] + target_indices
    )
    selected = [chunks[index] for index in selected_indices]
    context = "\n\n".join(
        f"[{rank}] 来源：{chunk['source']}（{chunk['heading']}）\n{chunk['text']}"
        for rank, chunk in enumerate(selected, 1)
    )
    return selected, context


def compress_context(
    chunks: list[dict], selected: list[dict], query: str, budget: int
) -> str:
    query_vector = embed_texts([QUERY_INSTRUCTION + query])[0]
    sentences = []
    for chunk in selected:
        for sentence in split_sentences(chunk["text"]):
            if len(sentence.strip()) >= 6:
                sentences.append(
                    (chunk["source"], chunk["heading"], sentence.strip())
                )
    if not sentences:
        return ""

    encoded = embed_texts([sentence for _, _, sentence in sentences])
    scores = encoded @ query_vector
    order = np.argsort(-scores)
    chosen = []
    used = 0
    for index in order:
        source, heading, sentence = sentences[index]
        line = f"[{source} / {heading}] {sentence}"
        if used + len(line) + 1 > budget and chosen:
            break
        chosen.append((int(index), line))
        used += len(line) + 1
    chosen.sort(key=lambda pair: pair[0])
    return "\n".join(line for _, line in chosen)


def keyword_coverage(answer: str, keywords: list[str]) -> float:
    normalized = answer.replace(" ", "").lower()
    return sum(
        keyword.replace(" ", "").lower() in normalized
        for keyword in keywords
    ) / len(keywords)


def answer(question: str, context: str) -> str:
    return chat(
        [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": (
                    f"资料：\n{context}\n\n问题：{question}\n"
                    "请根据资料简洁回答；资料不足时明确说无法回答。"
                ),
            },
        ],
        temperature=0.0,
        max_tokens=220,
    )


def main() -> None:
    chunks = load_chunks()
    vectors = build_or_load_index(chunks)
    search = build_hybrid_search(chunks, vectors)

    print("=" * 96)
    print("长上下文：Full / Truncation / Compression / RAG")
    print("=" * 96)

    rows = []
    for case in CASES:
        query = case["query"]
        selected, long_context = build_long_context(chunks, case["source"])
        truncated = long_context[:TRUNCATE_CHARS]
        compressed = compress_context(
            chunks, selected, query, COMPRESS_CHARS
        )
        rag_indices = search(query, RAG_K)
        rag_context = format_context(chunks, rag_indices, max_chars=3000)

        contexts = {
            "Full": long_context,
            "Truncation": truncated,
            "Compression": compressed,
            "RAG": rag_context,
        }
        case_rows = []
        print(f"\n问题：{query}")
        for name, context in contexts.items():
            response = answer(query, context)
            coverage = keyword_coverage(response, case["keywords"])
            case_rows.append((name, len(context), coverage, response))
            print(
                f"  {name:<12} 上下文={len(context):>5}字 "
                f"覆盖={coverage:>4.0%}  回答={response[:100].replace(chr(10), ' ')}"
            )
        rows.append(case_rows)

    print("\n" + "=" * 96)
    print("汇总（2 条问题平均）")
    print("=" * 96)
    print(f"{'策略':<14} {'平均上下文字符':>14} {'平均覆盖':>10} {'正确率':>8}")
    print("-" * 54)
    for strategy_index, name in enumerate(
        ["Full", "Truncation", "Compression", "RAG"]
    ):
        chars = sum(row[strategy_index][1] for row in rows) / len(rows)
        coverage = sum(row[strategy_index][2] for row in rows) / len(rows)
        hit = sum(row[strategy_index][2] >= 1.0 for row in rows) / len(rows)
        print(f"{name:<14} {chars:>14.0f} {coverage:>9.0%} {hit:>8.0%}")

    print(
        "\n说明：\n"
        "1. Full 上下文保留全部信息，但 token 成本和 lost-in-the-middle 风险最高；\n"
        "2. Truncation 便宜但会直接丢掉末尾关键信息；\n"
        "3. 句级压缩按 query 相关性裁剪，预算可控；\n"
        "4. RAG 直接检索最相关分块，上下文最短；\n"
        "5. 长上下文不是越长越好：要按问题类型和预算选择 Full/压缩/RAG。"
    )


if __name__ == "__main__":
    main()
