"""BEIR SciFact：feature-based learned reranker。

不下载 neural cross-encoder，用 numpy 训练一个 pointwise 逻辑回归：
- 候选：Hybrid top-20
- 特征：BM25 分数/排名、Dense 分数/排名、Hybrid 分数、
  title/text 词重叠、字段长度
- 标签：train qrels 是否相关
- 在 train 内切分验证集选 L2，再在 test 300 条上报告

对比 Hybrid top-10 与 learned rerank top-10。

运行：
    uv run python learned_rerank.py
"""

import json
import math
from pathlib import Path

import numpy as np

from evaluate import (
    BM25,
    DATA_DIR,
    load_jsonl,
    load_qrels,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
    tokenize,
)

BASE_DIR = Path(__file__).resolve().parent
EMBED_PATH = BASE_DIR / "workspace" / "scifact_embeddings.npz"
MODEL_PATH = BASE_DIR / "workspace" / "learned_rerank_model.json"
RRF_K = 60
HYBRID_WEIGHTS = (1.0, 2.0)
CANDIDATES = 20
TOP_K = 10
FEATURE_NAMES = [
    "bm25_norm",
    "dense_score",
    "bm25_rr",
    "dense_rr",
    "hybrid_norm",
    "title_overlap",
    "text_overlap",
    "log_title_len",
    "log_text_len",
]


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30, 30)))


def train_logistic(
    features: np.ndarray,
    labels: np.ndarray,
    l2: float,
    iterations: int = 500,
    learning_rate: float = 0.2,
) -> tuple[np.ndarray, float]:
    n_samples, n_features = features.shape
    weights = np.zeros(n_features, dtype=np.float32)
    bias = math.log(max(1e-6, labels.mean()) / max(1e-6, 1 - labels.mean()))
    count = max(1, n_samples)

    for _ in range(iterations):
        probabilities = sigmoid(features @ weights + bias)
        error = probabilities - labels
        gradient = features.T @ error / count + l2 * weights
        bias_gradient = float(error.mean())
        weights -= learning_rate * gradient
        bias -= learning_rate * bias_gradient

    return weights, bias


def query_feature(
    query: str,
    candidate_indices: list[int],
    doc_ids: list[str],
    bm25_scores: np.ndarray,
    dense_scores: np.ndarray,
    hybrid_scores: dict[int, float],
    title_tokens: list[list[str]],
    text_tokens: list[list[str]],
) -> np.ndarray:
    query_tokens = set(tokenize(query))
    query_count = max(1, len(query_tokens))

    bm25_max = max(float(bm25_scores.max()), 1e-9)
    hybrid_max = max(hybrid_scores.values(), default=1.0)
    bm25_order = np.argsort(-bm25_scores)
    dense_order = np.argsort(-dense_scores)
    bm25_rank = {int(index): rank for rank, index in enumerate(bm25_order, 1)}
    dense_rank = {
        int(index): rank for rank, index in enumerate(dense_order, 1)
    }

    rows = []
    for index in candidate_indices:
        title_overlap = len(query_tokens & set(title_tokens[index])) / query_count
        text_overlap = len(query_tokens & set(text_tokens[index])) / query_count
        rows.append(
            [
                float(bm25_scores[index]) / bm25_max,
                float(dense_scores[index]),
                1.0 / bm25_rank[index],
                1.0 / dense_rank[index],
                float(hybrid_scores[index]) / hybrid_max,
                title_overlap,
                text_overlap,
                math.log1p(len(title_tokens[index])),
                math.log1p(len(text_tokens[index])),
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def build_dataset(
    query_ids: list[str],
    queries: dict[str, str],
    qrels: dict[str, dict[str, int]],
    doc_ids: list[str],
    bm25: BM25,
    doc_vectors: np.ndarray,
    query_vectors: dict[str, np.ndarray],
    title_tokens: list[list[str]],
    text_tokens: list[list[str]],
    candidates: int = CANDIDATES,
) -> dict[str, dict]:
    dataset = {}
    for query_id in query_ids:
        query = queries[query_id]
        bm25_scores = np.asarray(bm25.scores(tokenize(query)))
        dense_scores = doc_vectors @ query_vectors[query_id]

        bm25_order = np.argsort(-bm25_scores)
        dense_order = np.argsort(-dense_scores)
        fused: dict[int, float] = {}
        for order, weight in zip((bm25_order, dense_order), HYBRID_WEIGHTS):
            for rank, doc_index in enumerate(order, 1):
                fused[int(doc_index)] = fused.get(int(doc_index), 0.0) + (
                    weight / (RRF_K + rank)
                )
        hybrid_order = sorted(fused, key=fused.__getitem__, reverse=True)
        candidate_indices = hybrid_order[:candidates]

        features = query_feature(
            query,
            candidate_indices,
            doc_ids,
            bm25_scores,
            dense_scores,
            fused,
            title_tokens,
            text_tokens,
        )
        labels = np.asarray(
            [
                1.0 if doc_ids[index] in qrels[query_id] else 0.0
                for index in candidate_indices
            ],
            dtype=np.float32,
        )
        dataset[query_id] = {
            "candidates": candidate_indices,
            "features": features,
            "labels": labels,
            "hybrid_order": candidate_indices,
        }
    return dataset


def evaluate_dataset(
    dataset: dict[str, dict],
    qrels: dict[str, dict[str, int]],
    doc_ids: list[str],
    weights: np.ndarray | None = None,
    bias: float = 0.0,
    mean: np.ndarray | None = None,
    std: np.ndarray | None = None,
) -> dict[str, float]:
    ndcg_values = []
    mrr_values = []
    recall_values = []

    for query_id, record in dataset.items():
        relevant = qrels[query_id]
        if weights is None:
            order = record["hybrid_order"][:TOP_K]
        else:
            features = (record["features"] - mean) / std
            scores = sigmoid(features @ weights + bias)
            ranked = np.argsort(-scores)
            order = [record["candidates"][index] for index in ranked[:TOP_K]]

        ranked_ids = [doc_ids[index] for index in order]
        ndcg_values.append(ndcg_at_k(ranked_ids, relevant))
        mrr_values.append(mrr_at_k(ranked_ids, relevant))
        recall_values.append(recall_at_k(ranked_ids, relevant, k=TOP_K))

    return {
        "nDCG@10": sum(ndcg_values) / len(ndcg_values),
        "MRR@10": sum(mrr_values) / len(mrr_values),
        "Recall@10": sum(recall_values) / len(recall_values),
    }


def main() -> None:
    if not EMBED_PATH.exists():
        raise SystemExit("请先运行 embed_scifact.py")

    corpus = load_jsonl(DATA_DIR / "corpus.jsonl")
    queries = {
        item["_id"]: item["text"]
        for item in load_jsonl(DATA_DIR / "queries.jsonl")
    }
    train_qrels = load_qrels(DATA_DIR / "qrels" / "train.tsv")
    test_qrels = load_qrels(DATA_DIR / "qrels" / "test.tsv")

    doc_ids = [item["_id"] for item in corpus]
    title_tokens = [tokenize(item.get("title", "")) for item in corpus]
    text_tokens = [tokenize(item.get("text", "")) for item in corpus]
    combined_tokens = [
        title + text for title, text in zip(title_tokens, text_tokens)
    ]
    bm25 = BM25(combined_tokens, 1.2, 0.5)

    data = np.load(EMBED_PATH)
    if [str(item) for item in data["doc_ids"]] != doc_ids:
        raise SystemExit("向量缓存与 corpus 顺序不一致")
    doc_vectors = data["doc_vectors"]
    query_vectors = {
        str(query_id): vector
        for query_id, vector in zip(data["query_ids"], data["query_vectors"])
    }

    train_ids = sorted(train_qrels)
    split = int(len(train_ids) * 0.8)
    fit_ids = train_ids[:split]
    validation_ids = train_ids[split:]

    print("=" * 82)
    print("BEIR SciFact：feature-based learned reranker")
    print("=" * 82)
    print(
        f"train queries={len(train_ids)} "
        f"(fit={len(fit_ids)}, validation={len(validation_ids)}) "
        f"test={len(test_qrels)}"
    )

    print("构建 train/validation/test 特征...")
    fit_data = build_dataset(
        fit_ids, queries, train_qrels, doc_ids, bm25, doc_vectors,
        query_vectors, title_tokens, text_tokens,
    )
    validation_data = build_dataset(
        validation_ids, queries, train_qrels, doc_ids, bm25, doc_vectors,
        query_vectors, title_tokens, text_tokens,
    )
    test_data = build_dataset(
        sorted(test_qrels), queries, test_qrels, doc_ids, bm25, doc_vectors,
        query_vectors, title_tokens, text_tokens,
    )

    train_features = np.vstack(
        [record["features"] for record in fit_data.values()]
    )
    train_labels = np.concatenate(
        [record["labels"] for record in fit_data.values()]
    )
    mean = train_features.mean(axis=0)
    std = train_features.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    standardized = (train_features - mean) / std

    print(
        f"训练样本 {len(train_labels)}，正例 "
        f"{int(train_labels.sum())}（{train_labels.mean():.1%}）"
    )

    print("\n" + "=" * 82)
    print("validation 选 L2")
    print("=" * 82)
    best = None
    best_score = -1.0
    for l2 in (0.001, 0.01, 0.1, 1.0):
        weights, bias = train_logistic(standardized, train_labels, l2)
        metrics = evaluate_dataset(
            validation_data,
            train_qrels,
            doc_ids,
            weights,
            bias,
            mean,
            std,
        )
        print(f"  L2={l2:<6} nDCG@10={metrics['nDCG@10']:.4f}")
        if metrics["nDCG@10"] > best_score:
            best_score = metrics["nDCG@10"]
            best = (l2, weights, bias)

    assert best is not None
    l2, weights, bias = best
    print(f"\n最佳 L2={l2}")

    print("\n" + "=" * 82)
    print("test 评测")
    print("=" * 82)
    baseline = evaluate_dataset(test_data, test_qrels, doc_ids)
    reranked = evaluate_dataset(
        test_data, test_qrels, doc_ids, weights, bias, mean, std
    )

    print(f"{'方案':<24} {'nDCG@10':>9} {'MRR@10':>9} {'Recall@10':>10}")
    print("-" * 56)
    print(
        f"{'Hybrid top-10':<24} {baseline['nDCG@10']:>8.4f} "
        f"{baseline['MRR@10']:>8.4f} {baseline['Recall@10']:>9.4f}"
    )
    print(
        f"{'Learned rerank top-10':<24} {reranked['nDCG@10']:>8.4f} "
        f"{reranked['MRR@10']:>8.4f} {reranked['Recall@10']:>9.4f}"
    )
    print(
        f"\nnDCG@10 差值："
        f"{reranked['nDCG@10'] - baseline['nDCG@10']:+.4f}"
    )

    print("\n特征权重（标准化后）：")
    for name, weight in sorted(
        zip(FEATURE_NAMES, weights), key=lambda item: abs(item[1]), reverse=True
    ):
        print(f"  {name:<16} {weight:+.4f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.write_text(
        json.dumps(
            {
                "feature_names": FEATURE_NAMES,
                "mean": mean.tolist(),
                "std": std.tolist(),
                "weights": weights.tolist(),
                "bias": bias,
                "l2": l2,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n模型已保存：{MODEL_PATH}")

    print(
        "\n说明：\n"
        "1. 这是 feature-based pointwise LTR，不是 neural cross-encoder；\n"
        "2. 候选只来自 Hybrid top-20，rerank 无法召回候选外文档；\n"
        "3. L2 在 train 内验证集上选，test 300 条只报告；\n"
        "4. 特征权重可解释，但上限受候选生成和特征质量限制；\n"
        "5. 下一步可换 LambdaMART / cross-encoder / 更多特征。"
    )


if __name__ == "__main__":
    main()
