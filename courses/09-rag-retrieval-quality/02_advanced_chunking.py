"""Lesson 02：进阶分块 —— Parent-child 与 Contextual Retrieval

三种分块策略：
1. baseline：按标题/固定长度的普通分块
2. parent-child：小分块用于检索，命中后返回所属的父章节作为上下文
3. contextual：给每个分块补上文档/章节上下文（Contextual Retrieval 的轻量版）

用同一套 16 条 gold 评测，比较 BM25 与 Dense 的 hit@1 / hit@4 / MRR。

说明：Anthropic 的 Contextual Retrieval 用 LLM 为每个分块生成上下文；
本课先用“文档标题 + 章节标题”的程序化上下文演示机制，
生产环境可以替换为 LLM 生成。

运行：
    uv run python 02_advanced_chunking.py
"""

import numpy as np

from dense_retrieval import QUERY_INSTRUCTION, build_or_load_index, embed_texts
from rag_common import (
    BM25,
    DATA_DIR,
    chunk_document,
    chunk_text,
    load_chunks,
    load_eval,
    match_rank,
    tokenize,
)

TOP_K = 6


def doc_titles() -> dict[str, str]:
    titles = {}
    for path in sorted(DATA_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = next(
            (
                line.lstrip("# ").strip()
                for line in text.splitlines()
                if line.startswith("# ")
            ),
            path.name,
        )
        titles[path.name] = title
    return titles


def parent_child_chunks() -> list[dict]:
    """父章节作为上下文，子分块作为检索单元。"""
    chunks: list[dict] = []
    for path in sorted(DATA_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        # 用一个很大的 size 让 chunk_document 只按标题切出父章节
        parents = chunk_document(path.name, text, size=100000, overlap=0)
        for parent in parents:
            for child in chunk_text(parent["text"], size=140, overlap=20):
                chunks.append(
                    {
                        "source": path.name,
                        "heading": parent["heading"],
                        "text": child,
                        "parent_text": parent["text"],
                    }
                )
    return chunks


def contextual_chunks() -> list[dict]:
    """给每个分块加程序化文档/章节上下文。"""
    titles = doc_titles()
    chunks = load_chunks()
    contextualized = []
    for chunk in chunks:
        title = titles.get(chunk["source"], chunk["source"])
        prefix = f"文档《{title}》，章节《{chunk['heading']}》。"
        contextualized.append(
            {
                **chunk,
                "text": prefix + "\n" + chunk["text"],
            }
        )
    return contextualized


def evaluate(chunks: list[dict], query_vectors: dict) -> dict:
    bm25 = BM25(
        [tokenize(chunk["text"]) + tokenize(chunk["heading"]) for chunk in chunks]
    )
    vectors = build_or_load_index(chunks)
    eval_set = load_eval()

    bm25_hit1 = bm25_hit4 = 0
    bm25_mrr = 0.0
    dense_hit1 = dense_hit4 = 0
    dense_mrr = 0.0

    for item in eval_set:
        ranked_bm25 = bm25.top_k(item["query"], len(chunks))
        rank_bm25 = match_rank(ranked_bm25, chunks, item)
        if rank_bm25:
            bm25_hit1 += rank_bm25 == 1
            bm25_hit4 += rank_bm25 <= 4
            bm25_mrr += 1.0 / rank_bm25

        scores = vectors @ query_vectors[item["query"]]
        order = np.argsort(-scores)[: len(chunks)]
        ranked_dense = [(float(scores[idx]), int(idx)) for idx in order]
        rank_dense = match_rank(ranked_dense, chunks, item)
        if rank_dense:
            dense_hit1 += rank_dense == 1
            dense_hit4 += rank_dense <= 4
            dense_mrr += 1.0 / rank_dense

    n = len(eval_set)
    return {
        "chunks": len(chunks),
        "avg_len": sum(len(c["text"]) for c in chunks) / len(chunks),
        "bm25": (bm25_hit1 / n, bm25_hit4 / n, bm25_mrr / n),
        "dense": (dense_hit1 / n, dense_hit4 / n, dense_mrr / n),
    }


def main() -> None:
    eval_set = load_eval()
    queries = [item["query"] for item in eval_set]
    print(f"编码 {len(queries)} 条查询向量...")
    query_vectors = {
        query: embed_texts([QUERY_INSTRUCTION + query])[0] for query in queries
    }

    strategies = [
        ("baseline", load_chunks()),
        ("parent-child", parent_child_chunks()),
        ("contextual", contextual_chunks()),
    ]

    rows = []
    for name, chunks in strategies:
        metrics = evaluate(chunks, query_vectors)
        rows.append((name, metrics))

    print("\n" + "=" * 88)
    print("分块策略对比（16 条 gold 查询）")
    print("=" * 88)
    print(
        f"{'策略':<16} {'块数':>5} {'平均长度':>8} "
        f"{'BM25 hit@4':>11} {'BM25 MRR':>9} "
        f"{'Dense hit@4':>12} {'Dense MRR':>9}"
    )
    print("-" * 88)
    for name, metrics in rows:
        bm25_h1, bm25_h4, bm25_mrr = metrics["bm25"]
        dense_h1, dense_h4, dense_mrr = metrics["dense"]
        print(
            f"{name:<16} {metrics['chunks']:>5} {metrics['avg_len']:>8.0f} "
            f"{bm25_h4:>10.1%} {bm25_mrr:>9.3f} "
            f"{dense_h4:>11.1%} {dense_mrr:>9.3f}"
        )

    best_bm25 = max(rows, key=lambda row: row[1]["bm25"][2])
    best_dense = max(rows, key=lambda row: row[1]["dense"][2])
    print(
        f"\nBM25 最佳 MRR：{best_bm25[0]} "
        f"（{best_bm25[1]['bm25'][2]:.3f}）"
    )
    print(
        f"Dense 最佳 MRR：{best_dense[0]} "
        f"（{best_dense[1]['dense'][2]:.3f}）"
    )

    print(
        "\n说明：\n"
        "1. parent-child 用小分块提高检索粒度，命中后返回父章节保留上下文；\n"
        "2. contextual 给每个分块加文档/章节前缀，缓解“分块脱离上下文”的问题；\n"
        "3. 本课的 contextual 是程序化前缀；生产可用 LLM 生成更细的上下文；\n"
        "4. 分块策略没有绝对最优，必须用评测集验证。"
    )


if __name__ == "__main__":
    main()
