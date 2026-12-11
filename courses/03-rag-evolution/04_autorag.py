"""Lesson 04：AutoRAG —— 自动搜索 RAG 流水线配置

把之前手工做的调参正式化：在搜索空间里枚举
- 分块方式：标题分块 / 固定窗口，不同 size 与 overlap
- 检索器：BM25 / Dense / Hybrid（不同 RRF 权重）

用 dev 集（12 条查询）选出最佳配置，再在独立 test 集（4 条）上验证。
这能暴露一个常见陷阱：在评测集上反复调参，最后"提升"的只是过拟合。

运行：
    uv run python 04_autorag.py
"""

import numpy as np

from dense_retrieval import QUERY_INSTRUCTION, build_or_load_index, embed_texts
from rag_common import (
    DATA_DIR,
    BM25,
    evaluate_search,
    load_chunks,
    load_eval,
    tokenize,
)

TOP_CANDIDATES = 10
RRF_K = 60


def fixed_chunks(size: int, overlap: int) -> list[dict]:
    chunks: list[dict] = []
    step = max(1, size - overlap)
    for path in sorted(DATA_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for start in range(0, len(text), step):
            piece = text[start : start + size].strip()
            if piece:
                chunks.append(
                    {"source": path.name, "heading": "", "text": piece}
                )
    return chunks


def rrf_fuse(
    rankings: list[list[tuple[float, int]]],
    top_n: int,
    weights: tuple[float, ...],
    rrf_k: int = RRF_K,
) -> list[tuple[float, int]]:
    scores: dict[int, float] = {}
    for ranked, weight in zip(rankings, weights):
        for rank, (_, idx) in enumerate(ranked, 1):
            scores[idx] = scores.get(idx, 0.0) + weight / (rrf_k + rank)
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [(score, idx) for idx, score in ordered[:top_n]]


def main() -> None:
    eval_set = load_eval()
    dev_set, test_set = eval_set[:12], eval_set[12:]

    queries = [item["query"] for item in eval_set]
    print(f"编码 {len(queries)} 条评测查询...")
    query_vectors = {
        query: embed_texts([QUERY_INSTRUCTION + query])[0] for query in queries
    }

    def make_dense(vectors: np.ndarray):
        def search(query: str, k: int) -> list[tuple[float, int]]:
            scores = vectors @ query_vectors[query]
            order = np.argsort(-scores)[:k]
            return [(float(scores[i]), int(i)) for i in order]

        return search

    def make_hybrid(bm25: BM25, dense, weights: tuple[float, float]):
        def search(query: str, k: int) -> list[tuple[float, int]]:
            return rrf_fuse(
                [
                    bm25.top_k(query, TOP_CANDIDATES),
                    dense(query, TOP_CANDIDATES),
                ],
                k,
                weights,
            )

        return search

    # 搜索空间
    configs: list[tuple[str, list[dict], callable]] = []
    chunk_configs: list[tuple[str, list[dict]]] = []
    for size in [150, 250, 400, 800]:
        overlap = size // 5
        chunk_configs.append(
            (f"标题 size={size} ov={overlap}", load_chunks(size=size, overlap=overlap))
        )
    for size in [400, 800]:
        overlap = size // 5
        chunk_configs.append(
            (f"固定 size={size} ov={overlap}", fixed_chunks(size, overlap))
        )

    print("\n构建索引并枚举配置...")
    for chunk_label, chunks in chunk_configs:
        bm25 = BM25(
            [tokenize(c["text"]) + tokenize(c["heading"]) for c in chunks]
        )
        vectors = build_or_load_index(chunks)
        dense = make_dense(vectors)

        candidates = [
            ("BM25", lambda q, k, bm25=bm25: bm25.top_k(q, k)),
            ("Dense", dense),
            ("Hybrid 1:1", make_hybrid(bm25, dense, (1.0, 1.0))),
            ("Hybrid 2:1", make_hybrid(bm25, dense, (2.0, 1.0))),
            ("Hybrid 1:2", make_hybrid(bm25, dense, (1.0, 2.0))),
        ]
        for retriever_label, search_fn in candidates:
            configs.append(
                (f"{chunk_label} | {retriever_label}", chunks, search_fn)
            )

    print(f"\n共 {len(configs)} 个配置，在 dev 集上评测...")
    rows = []
    for label, chunks, search_fn in configs:
        hit1, hit4, mrr = evaluate_search(search_fn, chunks, dev_set)
        rows.append((label, chunks, search_fn, hit1, hit4, mrr))

    rows.sort(key=lambda row: row[5], reverse=True)

    print("\n" + "=" * 78)
    print("AutoRAG 排行榜（dev 集 12 条，按 MRR 排序，取前 10）")
    print("=" * 78)
    print(f"{'配置':<44} {'hit@1':>7} {'hit@4':>7} {'MRR':>7}")
    print("-" * 78)
    for label, _, _, hit1, hit4, mrr in rows[:10]:
        print(f"{label:<44} {hit1:>6.1%} {hit4:>6.1%} {mrr:>7.3f}")

    best_label, best_chunks, best_fn, best_h1, best_h4, best_mrr = rows[0]
    test_h1, test_h4, test_mrr = evaluate_search(best_fn, best_chunks, test_set)

    print("\n" + "=" * 78)
    print("最佳配置")
    print("=" * 78)
    print(f"  {best_label}")
    print(f"  dev : hit@1={best_h1:.1%}  hit@4={best_h4:.1%}  MRR={best_mrr:.3f}")
    print(
        f"  test: hit@1={test_h1:.1%}  hit@4={test_h4:.1%}  MRR={test_mrr:.3f}"
        f"  （独立 {len(test_set)} 条）"
    )
    print(
        "\n注意：小评测集上自动搜索很容易过拟合，dev 第一不等于真实最优；"
        "上线前要留独立测试集，并警惕把评测集当成调参集。"
    )


if __name__ == "__main__":
    main()
