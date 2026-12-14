"""BEIR SciFact：BM25 vs Dense vs Hybrid。

读取 embed_scifact.py 生成的向量缓存：
- Dense：qwen3-embedding:0.6b，文档/查询分别归一化
- Hybrid：BM25 + Dense 的 RRF，在 train 子集上选权重
- 最终在 test 300 条上报告

运行：
    uv run python embed_scifact.py   # 首次需要，耗时较长
    uv run python evaluate_dense_hybrid.py
"""

from pathlib import Path

import numpy as np

from evaluate import (
    BM25,
    DATA_DIR,
    average_precision,
    load_jsonl,
    load_qrels,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
    tokenize,
)

BASE_DIR = Path(__file__).resolve().parent
EMBED_PATH = BASE_DIR / "workspace" / "scifact_embeddings.npz"
RUN_PATH = BASE_DIR / "workspace" / "run_scifact_hybrid.trec"
RRF_K = 60
BM25_CONFIG = (1.2, 0.5)


def load_embeddings():
    if not EMBED_PATH.exists():
        raise SystemExit("缺少向量缓存，请先运行 embed_scifact.py")
    data = np.load(EMBED_PATH)
    return (
        [str(item) for item in data["doc_ids"]],
        data["doc_vectors"],
        [str(item) for item in data["query_ids"]],
        data["query_vectors"],
    )


def ranking_metrics(
    queries: dict[str, str],
    qrels: dict[str, dict[str, int]],
    ranking_fn,
) -> dict[str, float]:
    metrics = {"nDCG@10": [], "Recall@100": [], "MAP": [], "MRR@10": []}
    for query_id, relevant in qrels.items():
        if query_id not in queries:
            continue
        ranked_ids = ranking_fn(query_id)
        metrics["nDCG@10"].append(ndcg_at_k(ranked_ids, relevant))
        metrics["Recall@100"].append(recall_at_k(ranked_ids, relevant))
        metrics["MAP"].append(average_precision(ranked_ids, relevant))
        metrics["MRR@10"].append(mrr_at_k(ranked_ids, relevant))
    return {
        name: sum(values) / len(values) if values else 0.0
        for name, values in metrics.items()
    }


def rrf_order(
    bm25_order: list[int],
    dense_order: list[int],
    weights: tuple[float, float] = (1.0, 1.0),
) -> list[int]:
    scores: dict[int, float] = {}
    for order, weight in ((bm25_order, weights[0]), (dense_order, weights[1])):
        for rank, index in enumerate(order, 1):
            scores[index] = scores.get(index, 0.0) + weight / (RRF_K + rank)
    return sorted(scores, key=scores.__getitem__, reverse=True)


def main() -> None:
    corpus = load_jsonl(DATA_DIR / "corpus.jsonl")
    queries = {
        item["_id"]: item["text"]
        for item in load_jsonl(DATA_DIR / "queries.jsonl")
    }
    test_qrels = load_qrels(DATA_DIR / "qrels" / "test.tsv")
    train_qrels = load_qrels(DATA_DIR / "qrels" / "train.tsv")
    tune_qrels = dict(list(train_qrels.items())[:120])

    doc_ids, doc_vectors, query_ids, query_vectors = load_embeddings()
    corpus_ids = [item["_id"] for item in corpus]
    if corpus_ids != doc_ids:
        raise SystemExit("向量缓存的 doc_ids 与 corpus 顺序不一致")

    query_vector_by_id = {
        query_id: query_vectors[index]
        for index, query_id in enumerate(query_ids)
    }

    docs_tokens = [
        tokenize(f"{item.get('title', '')} {item.get('text', '')}")
        for item in corpus
    ]
    bm25 = BM25(docs_tokens, BM25_CONFIG[0], BM25_CONFIG[1])

    print("=" * 82)
    print("BEIR SciFact：BM25 / Dense / Hybrid")
    print("=" * 82)
    print(f"corpus={len(corpus)}  test queries={len(test_qrels)}  "
          f"dense dim={doc_vectors.shape[1]}")

    # 预先算好 BM25 / Dense 的完整排序，Hybrid 复用
    bm25_orders: dict[str, list[int]] = {}
    dense_orders: dict[str, list[int]] = {}

    needed_queries = set(test_qrels) | set(tune_qrels)
    print(f"计算 {len(needed_queries)} 条查询的 BM25 / Dense 排序...")
    for index, query_id in enumerate(sorted(needed_queries), 1):
        query_vector = query_vector_by_id[query_id]
        scores = doc_vectors @ query_vector
        dense_orders[query_id] = np.argsort(-scores).tolist()

        bm25_scores = bm25.scores(tokenize(queries[query_id]))
        bm25_orders[query_id] = sorted(
            range(len(doc_ids)), key=bm25_scores.__getitem__, reverse=True
        )
        if index % 100 == 0 or index == len(needed_queries):
            print(f"  已处理 {index}/{len(needed_queries)}")

    def ids(order: list[int]) -> list[str]:
        return [doc_ids[index] for index in order]

    print("\n" + "=" * 82)
    print("train 子集调 Hybrid RRF 权重（nDCG@10）")
    print("=" * 82)
    weight_options = [(1.0, 1.0), (2.0, 1.0), (1.0, 2.0), (1.5, 1.0)]
    best_weights = None
    best_score = -1.0
    for weights in weight_options:
        metrics = ranking_metrics(
            queries,
            tune_qrels,
            lambda query_id, w=weights: ids(
                rrf_order(bm25_orders[query_id], dense_orders[query_id], w)
            ),
        )
        print(
            f"  BM25×{weights[0]:<3} Dense×{weights[1]:<3} "
            f"nDCG@10={metrics['nDCG@10']:.4f}"
        )
        if metrics["nDCG@10"] > best_score:
            best_score = metrics["nDCG@10"]
            best_weights = weights

    assert best_weights is not None
    print(f"\n最佳权重：BM25×{best_weights[0]}, Dense×{best_weights[1]}")

    print("\n" + "=" * 82)
    print("test 评测")
    print("=" * 82)
    results = {}
    results["BM25"] = ranking_metrics(
        queries, test_qrels, lambda query_id: ids(bm25_orders[query_id])
    )
    results["Dense"] = ranking_metrics(
        queries, test_qrels, lambda query_id: ids(dense_orders[query_id])
    )
    results["Hybrid"] = ranking_metrics(
        queries,
        test_qrels,
        lambda query_id: ids(
            rrf_order(
                bm25_orders[query_id],
                dense_orders[query_id],
                best_weights,
            )
        ),
    )

    print(
        f"{'方法':<10} {'nDCG@10':>9} {'Recall@100':>12} "
        f"{'MAP':>8} {'MRR@10':>9}"
    )
    print("-" * 54)
    for name, metrics in results.items():
        print(
            f"{name:<10} {metrics['nDCG@10']:>8.4f} "
            f"{metrics['Recall@100']:>11.4f} {metrics['MAP']:>8.4f} "
            f"{metrics['MRR@10']:>9.4f}"
        )

    RUN_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RUN_PATH, "w", encoding="utf-8") as handle:
        for query_id in test_qrels:
            order = rrf_order(
                bm25_orders[query_id],
                dense_orders[query_id],
                best_weights,
            )
            for rank, index in enumerate(order[:1000], 1):
                score = 1.0 / (RRF_K + rank)
                handle.write(
                    f"{query_id} Q0 {doc_ids[index]} {rank} "
                    f"{score:.6f} scifact-hybrid\n"
                )
    print(f"\nHybrid run 文件：{RUN_PATH}")

    print(
        "\n说明：\n"
        "1. Dense 用 qwen3-embedding:0.6b，查询加英文 retrieval instruction；\n"
        "2. Hybrid 用 RRF，权重只在 train 子集上选；\n"
        "3. 这是真实 BEIR qrels，300 条 test 查询；\n"
        "4. 和 BEIR 论文比要看模型/分词/字段处理，不能只看一个数字；\n"
        "5. 下一步可试 rerank、字段权重、不同 embedding 模型。"
    )


if __name__ == "__main__":
    main()
