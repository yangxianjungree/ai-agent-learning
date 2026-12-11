"""Lesson 01：检索指标

同一套语料和 gold 标注，比较三种检索器：
- BM25
- Dense（qwen3-embedding）
- Hybrid（加权 RRF）

指标：
- hit@1 / hit@4：正确章节是否出现在前 1 / 前 4
- MRR：正确排名倒数的均值
- nDCG@6：把唯一 gold 的排名收益按 log 衰减
- 多跳覆盖率：5 个多跳问题的 Top-6 覆盖了多少所需来源

运行：
    uv run python 01_retrieval_metrics.py
"""

import math

import numpy as np

from dense_retrieval import QUERY_INSTRUCTION, build_or_load_index, embed_texts
from rag_common import BM25, load_chunks, load_eval, match_rank, tokenize

TOP_K = 6
CANDIDATES = 10
RRF_K = 60

MULTIHOP_QUERIES = [
    {
        "query": "BM25 和向量检索各自擅长什么？混合检索如何结合它们？",
        "sources": ["06-embeddings.md", "07-bm25.md", "09-hybrid-search.md"],
    },
    {
        "query": "给 Agent 文件权限的安全措施，和 MCP 的权限控制有什么相通之处？",
        "sources": ["12-mcp.md", "14-safety.md"],
    },
    {
        "query": "模型调用工具的过程是怎样的？MCP 与这个过程是什么关系？",
        "sources": ["02-tool-calling.md", "12-mcp.md"],
    },
    {
        "query": "上下文太长会有什么问题？上下文管理和 RAG 分别怎么应对？",
        "sources": ["03-context-management.md", "04-rag-intro.md"],
    },
    {
        "query": "混合检索里的 RRF 怎么计算？它和 BM25、向量检索是什么关系？",
        "sources": ["06-embeddings.md", "07-bm25.md", "09-hybrid-search.md"],
    },
]


def rrf_fuse(
    rankings: list[list[tuple[float, int]]],
    top_n: int,
    weights: tuple[float, float] = (2.0, 1.0),
) -> list[tuple[float, int]]:
    scores: dict[int, float] = {}
    for ranked, weight in zip(rankings, weights):
        for rank, (_, idx) in enumerate(ranked, 1):
            scores[idx] = scores.get(idx, 0.0) + weight / (RRF_K + rank)
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [(score, idx) for idx, score in ordered[:top_n]]


def main() -> None:
    chunks = load_chunks()
    eval_set = load_eval()
    vectors = build_or_load_index(chunks)

    bm25 = BM25(
        [tokenize(c["text"]) + tokenize(c["heading"]) for c in chunks]
    )

    all_queries = [item["query"] for item in eval_set] + [
        item["query"] for item in MULTIHOP_QUERIES
    ]
    print(f"编码 {len(all_queries)} 条查询向量...")
    query_vectors = {
        query: embed_texts([QUERY_INSTRUCTION + query])[0]
        for query in all_queries
    }

    def bm25_search(query: str, k: int) -> list[tuple[float, int]]:
        return bm25.top_k(query, k)

    def dense_search(query: str, k: int) -> list[tuple[float, int]]:
        scores = vectors @ query_vectors[query]
        order = np.argsort(-scores)[:k]
        return [(float(scores[i]), int(i)) for i in order]

    def hybrid_search(query: str, k: int) -> list[tuple[float, int]]:
        return rrf_fuse(
            [
                bm25_search(query, CANDIDATES),
                dense_search(query, CANDIDATES),
            ],
            k,
        )

    methods = [
        ("BM25", bm25_search),
        ("Dense", dense_search),
        ("Hybrid", hybrid_search),
    ]

    def retrieval_metrics(search_fn) -> dict:
        hit1 = hit4 = 0
        mrr = ndcg = 0.0
        failures = []

        for item in eval_set:
            ranked = search_fn(item["query"], len(chunks))
            rank = match_rank(ranked, chunks, item)
            if rank:
                hit1 += rank == 1
                hit4 += rank <= 4
                mrr += 1.0 / rank
                if rank <= TOP_K:
                    ndcg += 1.0 / math.log2(rank + 1)
            if rank is None or rank > 4:
                failures.append((item["query"], rank))

        n = len(eval_set)
        return {
            "hit@1": hit1 / n,
            "hit@4": hit4 / n,
            "MRR": mrr / n,
            "nDCG@6": ndcg / n,
            "failures": failures,
        }

    def multihop_coverage(search_fn) -> float:
        coverages = []
        for item in MULTIHOP_QUERIES:
            ranked = search_fn(item["query"], TOP_K)
            got = {chunks[idx]["source"] for _, idx in ranked}
            coverages.append(len(got & set(item["sources"])) / len(item["sources"]))
        return sum(coverages) / len(coverages)

    print("\n" + "=" * 78)
    print("检索指标对比（16 条单跳查询 + 5 条多跳查询）")
    print("=" * 78)
    print(
        f"{'方法':<8} {'hit@1':>7} {'hit@4':>7} {'MRR':>7} "
        f"{'nDCG@6':>8} {'多跳覆盖率':>10}"
    )
    print("-" * 78)
    results = {}
    for name, search_fn in methods:
        metrics = retrieval_metrics(search_fn)
        results[name] = metrics
        print(
            f"{name:<8} {metrics['hit@1']:>6.1%} {metrics['hit@4']:>6.1%} "
            f"{metrics['MRR']:>7.3f} {metrics['nDCG@6']:>7.3f} "
            f"{multihop_coverage(search_fn):>9.1%}"
        )

    print("\n未进入 Top-4 的查询（以最佳方法 Hybrid 为例）：")
    seen = set()
    for query, rank in results["Hybrid"]["failures"]:
        if query in seen:
            continue
        seen.add(query)
        display = "未命中" if rank is None else f"第 {rank} 名"
        print(f"  - {query}  → {display}")
    if not seen:
        print("  （无）")

    print(
        "\n说明：\n"
        "1. 16 条评测样本很小，指标差异容易被单条查询左右；\n"
        "2. hit@k 奖励「出现在前 k」，MRR/nDCG 奖励「排得更靠前」；\n"
        "3. 多跳问题用覆盖率衡量「所需来源是否都被召回」，"
        "单跳 hit@k 不足以反映这一点。"
    )


if __name__ == "__main__":
    main()
