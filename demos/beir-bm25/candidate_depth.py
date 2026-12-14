"""BEIR SciFact：候选深度对 LambdaMART 的影响。

候选池深度：20 / 50 / 100（都来自 Hybrid top-N），
特征与 LambdaMART 配置不变，比较：

- 候选越多，相关文档越可能进入候选池（Recall@10 潜力）
- 但 rerank 输入变长、成本上升
- test 300 条只报告，early stopping 用 validation

运行：
    uv run python candidate_depth.py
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
from lambdamart_rerank import evaluate_lambdamart, flatten_dataset
from learned_rerank import TOP_K, build_dataset

BASE_DIR = Path(__file__).resolve().parent
EMBED_PATH = BASE_DIR / "workspace" / "scifact_embeddings.npz"
DEPTHS = (20, 50, 100)


def slice_dataset(dataset: dict[str, dict], depth: int) -> dict[str, dict]:
    return {
        query_id: {
            **record,
            "candidates": record["candidates"][:depth],
            "features": record["features"][:depth],
            "labels": record["labels"][:depth],
            "hybrid_order": record["hybrid_order"][:depth],
        }
        for query_id, record in dataset.items()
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

    max_depth = max(DEPTHS)
    print("=" * 88)
    print("BEIR SciFact：候选深度实验（LambdaMART）")
    print("=" * 88)
    print(f"构建特征一次（候选深度={max_depth}）...")
    fit_data = build_dataset(
        fit_ids, queries, train_qrels, doc_ids, bm25, doc_vectors,
        query_vectors, title_tokens, text_tokens, candidates=max_depth,
    )
    validation_data = build_dataset(
        validation_ids, queries, train_qrels, doc_ids, bm25, doc_vectors,
        query_vectors, title_tokens, text_tokens, candidates=max_depth,
    )
    test_data = build_dataset(
        sorted(test_qrels), queries, test_qrels, doc_ids, bm25, doc_vectors,
        query_vectors, title_tokens, text_tokens, candidates=max_depth,
    )

    # Hybrid top-10 baseline（与深度无关）
    baseline_ndcg, baseline_mrr, baseline_recall = [], [], []
    for query_id, record in test_data.items():
        relevant = test_qrels[query_id]
        ranked_ids = [doc_ids[index] for index in record["hybrid_order"][:TOP_K]]
        baseline_ndcg.append(ndcg_at_k(ranked_ids, relevant))
        baseline_mrr.append(mrr_at_k(ranked_ids, relevant))
        baseline_recall.append(recall_at_k(ranked_ids, relevant, k=TOP_K))
    print(
        f"Hybrid top-10 baseline："
        f"nDCG@10={sum(baseline_ndcg)/len(baseline_ndcg):.4f} "
        f"MRR@10={sum(baseline_mrr)/len(baseline_mrr):.4f} "
        f"Recall@10={sum(baseline_recall)/len(baseline_recall):.4f}"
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

    print("\n" + "=" * 88)
    print(
        f"{'深度':>5} {'训练样本':>9} {'最佳迭代':>8} "
        f"{'val nDCG':>9} {'test nDCG':>10} {'MRR@10':>8} {'Recall@10':>10}"
    )
    print("-" * 76)
    results = []
    for depth in DEPTHS:
        fit_slice = slice_dataset(fit_data, depth)
        validation_slice = slice_dataset(validation_data, depth)
        test_slice = slice_dataset(test_data, depth)

        fit_features, fit_labels, fit_groups = flatten_dataset(fit_slice)
        val_features, val_labels, val_groups = flatten_dataset(validation_slice)
        fit_labels = fit_labels.astype(int)
        val_labels = val_labels.astype(int)

        train_set = lgb.Dataset(
            fit_features, label=fit_labels, group=fit_groups
        )
        validation_set = lgb.Dataset(
            val_features,
            label=val_labels,
            group=val_groups,
            reference=train_set,
        )
        model = lgb.train(
            params,
            train_set,
            num_boost_round=400,
            valid_sets=[validation_set],
            valid_names=["validation"],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        metrics = evaluate_lambdamart(
            test_slice, test_qrels, doc_ids, model
        )
        results.append((depth, metrics, model))

        print(
            f"{depth:>5} {len(fit_labels):>9} {model.best_iteration:>8} "
            f"{model.best_score['validation']['ndcg@10']:>9.4f} "
            f"{metrics['nDCG@10']:>10.4f} {metrics['MRR@10']:>8.4f} "
            f"{metrics['Recall@10']:>10.4f}"
        )
        model.save_model(
            str(BASE_DIR / "workspace" / f"lambdamart_depth_{depth}.txt")
        )

    validation_best_depth, _, validation_best_model = max(
        results,
        key=lambda item: item[2].best_score["validation"]["ndcg@10"],
    )
    test_best_depth, test_best_metrics, _ = max(
        results, key=lambda item: item[1]["nDCG@10"]
    )
    print("-" * 76)
    print(
        f"按 validation 选深度：{validation_best_depth}（val nDCG="
        f"{validation_best_model.best_score['validation']['ndcg@10']:.4f}）"
    )
    print(
        f"test 上观察最佳：{test_best_depth}（nDCG="
        f"{test_best_metrics['nDCG@10']:.4f}，仅用于报告，"
        "不可拿 test 调参）"
    )
    print(
        f"test 最佳相对 Hybrid："
        f"{test_best_metrics['nDCG@10'] - sum(baseline_ndcg)/len(baseline_ndcg):+.4f}"
    )

    print(
        "\n说明：\n"
        "1. 候选越深，相关文档越可能被召回，但 rerank 特征和推理成本上升；\n"
        "2. 深度只影响候选池，不会改变 Hybrid top-10 baseline；\n"
        "3. 模型都只用 validation early stopping，test 300 条只报告；\n"
        "4. validation 选参可能乐观，最终看 test；\n"
        "5. 生产可按延迟预算选深度，并考虑两阶段召回。"
    )


if __name__ == "__main__":
    main()
