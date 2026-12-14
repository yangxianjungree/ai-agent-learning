"""Lesson 04：对话式 RAG 与记忆 —— 追问不能直接拿去检索

多轮对话里的追问常带指代和省略：
- “它需要对齐分数吗？”
- “结合之后效果会更好吗？”

直接拿追问去检索，可能完全跑偏。本课比较三种策略：
1. Raw：直接用当前追问检索
2. Full rewrite：把完整历史 + 当前问题交给 LLM 改写成独立查询
3. Summary memory：先把历史压缩成摘要，再用摘要改写

评测两条追问的检索来源覆盖率，并比较改写调用与历史字符数。

运行：
    uv run python 04_conversational_memory.py
"""

import re

from course_utils import build_hybrid_search, chat, source_coverage
from dense_retrieval import build_or_load_index
from rag_common import load_chunks

TOP_K = 4

TURNS = [
    {
        "query": "混合检索里的 RRF 怎么计算？",
        "follow_up": False,
        "sources": {"09-hybrid-search.md"},
    },
    {
        "query": "它需要对齐分数吗？",
        "follow_up": True,
        "sources": {"09-hybrid-search.md"},
    },
    {
        "query": "BM25 和向量检索各自擅长什么？",
        "follow_up": False,
        "sources": {"06-embeddings.md", "07-bm25.md", "09-hybrid-search.md"},
    },
    {
        "query": "结合之后效果会更好吗？",
        "follow_up": True,
        "sources": {"06-embeddings.md", "07-bm25.md", "09-hybrid-search.md"},
    },
]

REWRITE_SYSTEM = "你是查询改写器，只输出改写后的查询。 /no_think"
SUMMARY_SYSTEM = "你是对话摘要器，只输出中文摘要。 /no_think"


def clean_query(text: str) -> str:
    text = text.strip().split("\n")[0].strip()
    text = re.sub(r"^[\"'“”‘’]+|[\"'“”‘’]+$", "", text)
    return text or ""


def rewrite_with_history(history: list[str], query: str) -> str:
    history_text = "\n".join(f"- {item}" for item in history) or "（无）"
    prompt = (
        "对话历史（用户此前的问题）：\n"
        f"{history_text}\n\n"
        f"当前追问：{query}\n\n"
        "请把当前追问改写成一个独立、可检索的查询："
        "补全指代、省略和上下文，保留关键术语。"
        "只输出改写后的查询，不要解释。"
    )
    return clean_query(
        chat(
            [
                {"role": "system", "content": REWRITE_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=120,
        )
    )


def summarize_history(history: list[str]) -> str:
    history_text = "\n".join(f"- {item}" for item in history) or "（无）"
    prompt = (
        "请把下面的对话历史压缩成 1-2 句中文摘要，"
        "保留主题、实体和指代关系。只输出摘要。\n\n"
        f"{history_text}"
    )
    return clean_query(
        chat(
            [
                {"role": "system", "content": SUMMARY_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=150,
        )
    )


def rewrite_with_summary(summary: str, query: str) -> str:
    prompt = (
        f"历史摘要：{summary}\n\n"
        f"当前追问：{query}\n\n"
        "请把当前追问改写成一个独立、可检索的查询："
        "补全指代、省略和上下文，保留关键术语。"
        "只输出改写后的查询，不要解释。"
    )
    return clean_query(
        chat(
            [
                {"role": "system", "content": REWRITE_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=120,
        )
    )


def main() -> None:
    chunks = load_chunks()
    vectors = build_or_load_index(chunks)
    search = build_hybrid_search(chunks, vectors)

    print("=" * 88)
    print("多轮对话")
    print("=" * 88)
    for index, turn in enumerate(TURNS, 1):
        label = "追问" if turn["follow_up"] else "首问"
        print(f"  {index}. [{label}] {turn['query']}")

    history: list[str] = []
    rows = []
    full_rewrite_calls = 0
    summary_calls = 0

    for turn in TURNS:
        query = turn["query"]
        raw_indices = search(query, TOP_K)
        raw_coverage = source_coverage(
            raw_indices, chunks, turn["sources"]
        )

        row = {
            "query": query,
            "follow_up": turn["follow_up"],
            "raw_coverage": raw_coverage,
            "raw_indices": raw_indices,
        }

        if turn["follow_up"] and history:
            rewritten = rewrite_with_history(history, query)
            full_rewrite_calls += 1
            rewritten_indices = search(rewritten, TOP_K)
            row["rewritten"] = rewritten
            row["rewritten_coverage"] = source_coverage(
                rewritten_indices, chunks, turn["sources"]
            )
            row["rewritten_indices"] = rewritten_indices

            summary = summarize_history(history)
            summary_calls += 1
            summary_rewritten = rewrite_with_summary(summary, query)
            summary_calls += 1
            summary_indices = search(summary_rewritten, TOP_K)
            row["summary"] = summary
            row["summary_rewritten"] = summary_rewritten
            row["summary_coverage"] = source_coverage(
                summary_indices, chunks, turn["sources"]
            )
            row["summary_indices"] = summary_indices
            row["history_chars"] = sum(len(item) for item in history)
            row["summary_chars"] = len(summary)

        rows.append(row)
        history.append(query)

    follow_ups = [row for row in rows if row["follow_up"]]
    print("\n" + "=" * 88)
    print("追问检索：Raw vs 完整历史改写 vs 摘要记忆改写")
    print("=" * 88)
    print(
        f"{'追问':<26} {'Raw':>7} {'Full':>7} {'Summary':>8} "
        f"{'历史字符':>8} {'摘要字符':>8}"
    )
    print("-" * 72)
    for row in follow_ups:
        query = row["query"]
        if len(query) > 22:
            query = query[:22] + "…"
        print(
            f"{query:<26} {row['raw_coverage']:>6.0%} "
            f"{row['rewritten_coverage']:>6.0%} "
            f"{row['summary_coverage']:>7.0%} "
            f"{row['history_chars']:>8} {row['summary_chars']:>8}"
        )

    raw_average = sum(row["raw_coverage"] for row in follow_ups) / len(follow_ups)
    full_average = sum(
        row["rewritten_coverage"] for row in follow_ups
    ) / len(follow_ups)
    summary_average = sum(
        row["summary_coverage"] for row in follow_ups
    ) / len(follow_ups)
    print("-" * 72)
    print(
        f"{'平均覆盖率':<26} {raw_average:>6.0%} "
        f"{full_average:>6.0%} {summary_average:>7.0%}"
    )
    print(
        f"\n调用成本：完整历史改写 {full_rewrite_calls} 次；"
        f"摘要记忆 {summary_calls} 次（摘要 + 改写）。"
    )

    print("\n明细：")
    for row in follow_ups:
        print(f"\n追问：{row['query']}")
        print(f"  Raw 来源：{sorted({chunks[i]['source'] for i in row['raw_indices']})}")
        print(f"  Full 改写：{row['rewritten']}")
        print(
            f"    Full 来源："
            f"{sorted({chunks[i]['source'] for i in row['rewritten_indices']})}"
        )
        print(f"  Summary 摘要：{row['summary']}")
        print(f"    Summary 改写：{row['summary_rewritten']}")
        print(
            f"    Summary 来源："
            f"{sorted({chunks[i]['source'] for i in row['summary_indices']})}"
        )

    print(
        "\n说明：\n"
        "1. 追问里的“它/两者/结合之后”必须先补全指代，"
        "否则检索会跑到别的主题；\n"
        "2. 完整历史改写质量高，但历史越长 prompt 成本越高；\n"
        "3. 摘要记忆不一定省 token：本课历史很短，摘要反而更长；"
        "只有历史超过阈值时，摘要+改写才可能更便宜；\n"
        "4. 不是每条追问都需要改写；首问或自包含问题可以直接检索；\n"
        "5. 生产要设置历史长度上限、摘要更新频率和改写失败回退。"
    )


if __name__ == "__main__":
    main()
