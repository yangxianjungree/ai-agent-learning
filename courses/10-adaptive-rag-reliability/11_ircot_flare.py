"""Lesson 11：主动检索 —— IRCoT 与 FLARE-lite

在 5 条多跳查询上比较：
1. Single：原问题一次 Hybrid top-6
2. IRCoT：检索 -> 推理缺什么 -> 再检索，迭代 2 轮
3. FLARE-lite：先让模型标出需要检索的关键信息点，再检索补充

指标：所需来源覆盖率、检索次数、LLM 调用次数。

运行：
    uv run python 11_ircot_flare.py
"""

import re

from course_utils import (
    build_hybrid_search,
    chat,
    format_context,
    source_coverage,
)
from dense_retrieval import build_or_load_index
from rag_common import load_chunks

SINGLE_K = 6
IR_INITIAL_K = 3
IR_STEP_K = 2
IR_ROUNDS = 2
FLARE_INITIAL_K = 3
FLARE_STEP_K = 2
MERGED_K = 6

MULTIHOP_QUERIES = [
    {
        "query": (
            "我想比较 BM25 和向量检索的优缺点，并了解混合检索如何用 RRF "
            "结合两者，最后给出适合中文知识库的选型建议。"
        ),
        "sources": ["06-embeddings.md", "07-bm25.md", "09-hybrid-search.md"],
    },
    {
        "query": (
            "如果上下文窗口超限，截断、摘要和 RAG 各有什么优缺点？"
            "在 Agent 长对话场景下应该如何组合？"
        ),
        "sources": [
            "03-context-management.md",
            "04-rag-intro.md",
            "05-chunking.md",
        ],
    },
    {
        "query": (
            "MCP 如何标准化工具调用？在给 Agent 文件权限时，"
            "MCP 的权限控制和安全沙箱如何配合？"
        ),
        "sources": ["02-tool-calling.md", "12-mcp.md", "14-safety.md"],
    },
    {
        "query": (
            "混合检索里的 RRF 和重排序分别解决什么问题？"
            "它们和 BM25、向量检索的关系是什么？"
        ),
        "sources": ["06-embeddings.md", "07-bm25.md", "09-hybrid-search.md"],
    },
    {
        "query": (
            "本地部署 qwen3 时，量化、上下文长度和向量索引"
            "分别如何影响成本和延迟？"
        ),
        "sources": [
            "15-local-models.md",
            "03-context-management.md",
            "08-vector-index.md",
        ],
    },
]

IR_SYSTEM = "你是检索推理助手，只输出一个子问题或 DONE。 /no_think"
FLARE_SYSTEM = "你是检索规划器，只输出 [SEARCH: ...] 标记。 /no_think"


def merge_unique(index_lists: list[list[int]], limit: int) -> list[int]:
    merged = []
    seen = set()
    for indices in index_lists:
        for index in indices:
            if index in seen:
                continue
            seen.add(index)
            merged.append(index)
            if len(merged) >= limit:
                return merged
    return merged


def clean_line(text: str) -> str:
    return text.strip().split("\n")[0].strip().strip("\"'“”‘’")


def ircot(question: str, search, chunks) -> tuple[list[int], list[str]]:
    indices = search(question, IR_INITIAL_K)
    sub_questions: list[str] = []

    for _ in range(IR_ROUNDS):
        context = format_context(chunks, indices, max_chars=2500)
        prompt = (
            f"原问题：{question}\n\n"
            f"已检索资料：\n{context}\n\n"
            "请判断为了回答问题还缺少什么信息，并给出下一个检索子问题。"
            "只输出一个子问题；如果资料已经足够，只输出 DONE。"
        )
        text = chat(
            [
                {"role": "system", "content": IR_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=120,
        )
        sub_question = clean_line(text)
        if not sub_question or sub_question.upper() == "DONE":
            break
        if sub_question in sub_questions:
            break
        sub_questions.append(sub_question)
        indices = merge_unique(
            [indices, search(sub_question, IR_STEP_K)], MERGED_K
        )

    return indices, sub_questions


def flare_lite(question: str, search, chunks) -> tuple[list[int], list[str]]:
    indices = search(question, FLARE_INITIAL_K)
    prompt = (
        f"问题：{question}\n\n"
        "请列出回答该问题最需要检索的 1-2 个关键信息点/关键词。"
        "每个用一行 [SEARCH: 关键词] 表示，只输出标记，不要回答问题。"
    )
    text = chat(
        [
            {"role": "system", "content": FLARE_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        max_tokens=120,
    )
    search_terms = [
        term.strip()
        for term in re.findall(r"\[SEARCH:\s*([^\]]+)\]", text)
        if term.strip()
    ]
    for term in search_terms[:2]:
        indices = merge_unique(
            [indices, search(term, FLARE_STEP_K)], MERGED_K
        )
    return indices, search_terms


def main() -> None:
    chunks = load_chunks()
    vectors = build_or_load_index(chunks)
    search = build_hybrid_search(chunks, vectors)

    print("=" * 92)
    print("多跳查询：Single vs IRCoT vs FLARE-lite")
    print("=" * 92)

    rows = []
    for item in MULTIHOP_QUERIES:
        query = item["query"]
        expected = set(item["sources"])

        single_indices = search(query, SINGLE_K)
        ircot_indices, sub_questions = ircot(query, search, chunks)
        flare_indices, search_terms = flare_lite(query, search, chunks)

        rows.append(
            {
                "query": query,
                "single": source_coverage(single_indices, chunks, expected),
                "ircot": source_coverage(ircot_indices, chunks, expected),
                "flare": source_coverage(flare_indices, chunks, expected),
                "sub_questions": sub_questions,
                "search_terms": search_terms,
            }
        )

    print(
        f"{'查询':<34} {'Single':>7} {'IRCoT':>7} {'FLARE':>7}"
    )
    print("-" * 60)
    for row in rows:
        query = row["query"]
        if len(query) > 30:
            query = query[:30] + "…"
        print(
            f"{query:<34} {row['single']:>6.0%} "
            f"{row['ircot']:>7.0%} {row['flare']:>7.0%}"
        )
    print("-" * 60)
    print(
        f"{'平均':<34} "
        f"{sum(r['single'] for r in rows)/len(rows):>6.0%} "
        f"{sum(r['ircot'] for r in rows)/len(rows):>7.0%} "
        f"{sum(r['flare'] for r in rows)/len(rows):>7.0%}"
    )

    print("\n" + "=" * 92)
    print("成本")
    print("=" * 92)
    print(f"{'策略':<14} {'平均检索次数':>12} {'平均 LLM 调用':>13}")
    print("-" * 42)
    print(f"{'Single':<14} {1.0:>12.1f} {0.0:>13.1f}")
    print(f"{'IRCoT':<14} {1.0 + IR_ROUNDS:>12.1f} {IR_ROUNDS:>13.1f}")
    print(f"{'FLARE-lite':<14} {1.0 + 2:>12.1f} {1.0:>13.1f}")

    print("\n明细：")
    for row in rows:
        print(f"\n问题：{row['query']}")
        print(f"  IRCoT 子问题：{row['sub_questions']}")
        print(f"  FLARE 检索词：{row['search_terms']}")
        print(
            f"  覆盖率：Single={row['single']:.0%} "
            f"IRCoT={row['ircot']:.0%} FLARE={row['flare']:.0%}"
        )

    print(
        "\n说明：\n"
        "1. IRCoT 用“推理缺什么 -> 再检索”补多跳信息，但可能重复检索/漂移；\n"
        "2. FLARE-lite 先标出不确定点再检索，依赖模型能否提出好检索词；\n"
        "3. 主动检索增加轮次和延迟，必须和单次检索比较收益；\n"
        "4. 本课只有 5 条多跳查询，结论要看具体子问题和覆盖明细；\n"
        "5. 生产要限制最大轮次、去重并缓存子问题。"
    )


if __name__ == "__main__":
    main()
