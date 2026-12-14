"""Lesson 02：查询分解 —— 多跳问题的收益与代价

单跳检索把整个多跳问题当成一个查询，可能只召回其中一跳。
本课用 qwen3 把问题拆成 2-3 个子问题，分别检索后合并上下文。

对比：
- Single：原问题直接 Hybrid top-6
- Decomposed：每个子问题 Hybrid top-3，合并去重，最多 6 个块

指标：所需来源覆盖率、检索次数、上下文块数。

注意：分解不是必然更好。本课语料上单次 Hybrid 已经很强，
分解平均覆盖持平，但部分查询提升、部分查询反而下降；
重点观察“什么时候值得分解”，而不是盲目增加检索次数。

运行：
    uv run python 02_query_decomposition.py
"""

import json

from course_utils import build_hybrid_search, chat, parse_json, source_coverage
from dense_retrieval import build_or_load_index
from rag_common import BASE_DIR, load_chunks

WORKSPACE = BASE_DIR / "workspace" / "lesson02"
CACHE_PATH = WORKSPACE / "decompositions.json"

TOP_K = 6
SUB_TOP_K = 3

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

DECOMPOSE_SYSTEM = "你是查询分解器，只输出 JSON 数组。 /no_think"


def decompose(query: str) -> list[str]:
    prompt = (
        "请把下面的多跳问题拆成 2-3 个可以独立检索的子问题。\n"
        "要求：\n"
        "1. 每个子问题只覆盖原问题的一部分；\n"
        "2. 保留关键术语，不要引入新事实；\n"
        "3. 按从基础到综合的顺序排列；\n"
        "4. 只输出 JSON 字符串数组，例如 "
        '["子问题1", "子问题2"]。\n\n'
        f"问题：{query}"
    )
    text = chat(
        [
            {"role": "system", "content": DECOMPOSE_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
        max_tokens=250,
    )
    data = parse_json(text)
    if isinstance(data, list):
        sub_queries = [
            str(item).strip() for item in data if str(item).strip()
        ]
        if sub_queries:
            return sub_queries[:3]
    return [query]


def load_or_build_decompositions() -> dict[str, list[str]]:
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    decompositions: dict[str, list[str]] = {}
    if CACHE_PATH.exists():
        decompositions = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        print(f"加载分解缓存：{CACHE_PATH.name}")

    missing = [
        item for item in MULTIHOP_QUERIES if item["query"] not in decompositions
    ]
    if missing:
        print(f"分解 {len(missing)} 条新查询...")
        for index, item in enumerate(missing, 1):
            sub_queries = decompose(item["query"])
            decompositions[item["query"]] = sub_queries
            print(f"  {index}/{len(missing)}  {item['query']}")
            for sub_query in sub_queries:
                print(f"    - {sub_query}")

        CACHE_PATH.write_text(
            json.dumps(decompositions, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return decompositions


def merge_indices(
    index_lists: list[list[int]], limit: int
) -> list[int]:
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


def main() -> None:
    chunks = load_chunks()
    vectors = build_or_load_index(chunks)
    search = build_hybrid_search(chunks, vectors)
    decompositions = load_or_build_decompositions()

    rows = []
    for item in MULTIHOP_QUERIES:
        query = item["query"]
        expected = set(item["sources"])

        single_indices = search(query, TOP_K)
        single_coverage = source_coverage(single_indices, chunks, expected)

        sub_queries = decompositions[query]
        sub_indices = [
            search(sub_query, SUB_TOP_K) for sub_query in sub_queries
        ]
        merged_indices = merge_indices(sub_indices, TOP_K)
        decomposed_coverage = source_coverage(
            merged_indices, chunks, expected
        )

        rows.append(
            {
                "query": query,
                "expected": expected,
                "sub_queries": sub_queries,
                "single_indices": single_indices,
                "merged_indices": merged_indices,
                "single_coverage": single_coverage,
                "decomposed_coverage": decomposed_coverage,
            }
        )

    print("\n" + "=" * 90)
    print("多跳查询：单次检索 vs 查询分解")
    print("=" * 90)
    print(
        f"{'查询':<38} {'单次覆盖':>8} {'分解覆盖':>8} "
        f"{'检索次数':>8} {'块数':>6}"
    )
    print("-" * 76)
    for row in rows:
        query = row["query"]
        if len(query) > 34:
            query = query[:34] + "…"
        print(
            f"{query:<38} {row['single_coverage']:>7.0%} "
            f"{row['decomposed_coverage']:>8.0%} "
            f"{len(row['sub_queries']):>8} {len(row['merged_indices']):>6}"
        )

    average_single = sum(row["single_coverage"] for row in rows) / len(rows)
    average_decomposed = sum(
        row["decomposed_coverage"] for row in rows
    ) / len(rows)
    print("-" * 76)
    print(
        f"{'平均':<38} {average_single:>7.0%} "
        f"{average_decomposed:>8.0%}"
    )

    print("\n明细：")
    for row in rows:
        print(f"\n问题：{row['query']}")
        print(f"  子问题：{row['sub_queries']}")
        single_sources = sorted(
            {chunks[index]["source"] for index in row["single_indices"]}
        )
        merged_sources = sorted(
            {chunks[index]["source"] for index in row["merged_indices"]}
        )
        print(f"  Single 来源：{single_sources}")
        print(f"  Decomposed 来源：{merged_sources}")
        missing = row["expected"] - set(merged_sources)
        if missing:
            print(f"  仍未覆盖：{sorted(missing)}")

    print(
        "\n说明：\n"
        "1. 查询分解把“一次大检索”换成“多次小检索”，"
        "适合单次检索漏掉某一跳的问题；\n"
        "2. 本课平均覆盖没有提升（80% vs 80%），"
        "但部分查询提升（上下文、MCP），部分查询下降（RRF）；\n"
        "3. 子问题漂移会引入无关来源；拆得太碎会丢上下文，拆得太粗等于没拆；\n"
        "4. 代价是检索次数和上下文预算成倍增加；\n"
        "5. 生产应先用单次检索 baseline，按查询难度/置信度选择性分解，"
        "并逐条评测收益。"
    )


if __name__ == "__main__":
    main()
