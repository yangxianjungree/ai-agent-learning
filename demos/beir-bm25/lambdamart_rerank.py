"""BEIR SciFact：LightGBM LambdaMART reranker。

复用 learned_rerank.py 的候选与 9 个特征，把逻辑回归换成 LambdaMART：
- 候选：Hybrid top-20
- 训练：train 647 条查询，validation 162 条 early stopping
- test 300 条只报告

运行：
    uv run python lambdamart_rerank.py
"""

from pathlib import Path

import lightgbm as lgb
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
from learned_rerank import (
    CANDIDATES,
    FEATURE_NAMES,
    TOP_K,
    build_dataset,
)

BASE_DIR = Path(__file__).resolve().parent
EMBED_PATH = BASE_DIR / "workspace" / "scifact_embeddings.npz"
MODEL_PATH = BASE_DIR / "workspace" / "lambdamart_model.txt"


def flatten_dataset(dataset: dict[str, dict]) -> tuple[np.ndarray, np.ndarray, list[int]]:
    features = np.vstack([record["features"] for record in dataset.values()])
    labels = np.concatenate([record["labels"] for record in dataset.values()])
    groups = [len(record["features"]) for record in dataset.values()]
    return features, labels, groups


def evaluate_lambdamart(
    dataset: dict[str, dict],
    qrels: dict[str, dict[str, int]],
    doc_ids: list[str],
    model: lgb.Booster,
) -> dict[str, float]:
    ndcg_values = []
    mrr_values = []
    recall_values = []
    for query_id, record in dataset.items():
        relevant = qrels[query_id]
        scores = model.predict(record["features"])
        ranked = np.argsort(-scores)[:TOP_K]
        ranked_ids = [doc_ids[record["candidates"][index]] for index in ranked]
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
    print("BEIR SciFact：LightGBM LambdaMART")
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

    fit_features, fit_labels, fit_groups = flatten_dataset(fit_data)
    val_features, val_labels, val_groups = flatten_dataset(validation_data)
    fit_labels = fit_labels.astype(int)
    val_labels = val_labels.astype(int)
    print(
        f"训练样本 {len(fit_labels)}，"
        f"正例 {int(fit_labels.sum())}（{fit_labels.mean():.1%}）"
    )
    validation_baseline = []
    for query_id, record in validation_data.items():
        ranked_ids = [
            doc_ids[index] for index in record["hybrid_order"][:TOP_K]
        ]
        validation_baseline.append(
            ndcg_at_k(ranked_ids, train_qrels[query_id])
        )
    print(
        f"validation Hybrid baseline nDCG@10="
        f"{sum(validation_baseline) / len(validation_baseline):.4f}"
    )

    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [10],
        "learning_rate": 0.05,
        "num_leaves": 15,
        "min_data_in_leaf": 20,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.9,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "verbose": -1,
        "seed": 42,
        "num_threads": 4,
    }

    train_set = lgb.Dataset(
        fit_features, label=fit_labels, group=fit_groups
    )
    validation_set = lgb.Dataset(
        val_features, label=val_labels, group=val_groups, reference=train_set
    )

    print("\n训练 LambdaMART（early stopping on validation nDCG@10）...")
    model = lgb.train(
        params,
        train_set,
        num_boost_round=400,
        valid_sets=[validation_set],
        valid_names=["validation"],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    print(f"最佳迭代：{model.best_iteration}，"
          f"validation nDCG@10={model.best_score['validation']['ndcg@10']:.4f}")

    print("\n" + "=" * 82)
    print("test 评测")
    print("=" * 82)
    baseline = {}
    # 复用 learned_rerank 的 baseline 逻辑：Hybrid top-10
    base_ndcg, base_mrr, base_recall = [], [], []
    for query_id, record in test_data.items():
        relevant = test_qrels[query_id]
        ranked_ids = [doc_ids[index] for index in record["hybrid_order"][:TOP_K]]
        base_ndcg.append(ndcg_at_k(ranked_ids, relevant))
        base_mrr.append(mrr_at_k(ranked_ids, relevant))
        base_recall.append(recall_at_k(ranked_ids, relevant, k=TOP_K))
    baseline = {
        "nDCG@10": sum(base_ndcg) / len(base_ndcg),
        "MRR@10": sum(base_mrr) / len(base_mrr),
        "Recall@10": sum(base_recall) / len(base_recall),
    }
    reranked = evaluate_lambdamart(test_data, test_qrels, doc_ids, model)

    print(f"{'方案':<24} {'nDCG@10':>9} {'MRR@10':>9} {'Recall@10':>10}")
    print("-" * 56)
    print(
        f"{'Hybrid top-10':<24} {baseline['nDCG@10']:>8.4f} "
        f"{baseline['MRR@10']:>8.4f} {baseline['Recall@10']:>9.4f}"
    )
    print(
        f"{'LambdaMART top-10':<24} {reranked['nDCG@10']:>8.4f} "
        f"{reranked['MRR@10']:>8.4f} {reranked['Recall@10']:>9.4f}"
    )
    print(
        f"\nnDCG@10 差值："
        f"{reranked['nDCG@10'] - baseline['nDCG@10']:+.4f}"
    )

    importance = model.feature_importance(importance_type="gain")
    print("\n特征重要性（gain）：")
    for name, value in sorted(
        zip(FEATURE_NAMES, importance), key=lambda item: item[1], reverse=True
    ):
        print(f"  {name:<16} {value:.1f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(MODEL_PATH))
    print(f"\n模型已保存：{MODEL_PATH}")

    print(
        "\n说明：\n"
        "1. LambdaMART 直接优化排序指标，比 pointwise 逻辑回归更贴近 nDCG；\n"
        "2. 候选仍来自 Hybrid top-20，rerank 无法召回候选外文档；\n"
        "3. early stopping 只用 validation，test 300 条只报告；\n"
        "4. 9 个手工特征上限有限，下一步可加 cross-encoder 分数/更多特征；\n"
        "5. LightGBM 模型比神经网络轻，推理成本低。"
    )


if __name__ == "__main__":
    main()
