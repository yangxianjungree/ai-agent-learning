"""BEIR SciFact：把 cross-encoder 分数作为 LambdaMART 特征。

思路：
- 9 个手工特征（Hybrid/BM25/Dense/重叠/长度）
- 第 10 个特征：MiniLM cross-encoder 的 (query, title+abstract) 分数
- 用 LambdaMART 学习如何组合这些特征

MiniLM 单独 rerank 会伤 Hybrid，但作为特征可能被模型选择性使用。

运行：
    HF_ENDPOINT=https://hf-mirror.com uv run python neural_feature_rerank.py
"""

import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
from sentence_transformers import CrossEncoder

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
from learned_rerank import FEATURE_NAMES, TOP_K, build_dataset

BASE_DIR = Path(__file__).resolve().parent
EMBED_PATH = BASE_DIR / "workspace" / "scifact_embeddings.npz"
SCORE_CACHE = (
    BASE_DIR / "workspace" / f"minilm_rerank_scores_depth{int(os.getenv('DEPTH', '20'))}.json"
)
MODEL_PATH = (
    BASE_DIR / "workspace" / f"lambdamart_minilm_depth{int(os.getenv('DEPTH', '20'))}.txt"
)
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEPTH = int(os.getenv("DEPTH", "20"))
NINE_FEATURE_Ndcg = {20: 0.7485, 50: 0.7540, 100: 0.7566}


def score_candidates(
    dataset: dict[str, dict],
    queries: dict[str, str],
    doc_by_id: dict[str, dict],
    doc_ids: list[str],
    model: CrossEncoder,
) -> dict[str, list[float]]:
    query_ids = []
    pairs = []
    for query_id, record in dataset.items():
        query = queries[query_id]
        for doc_index in record["candidates"]:
            document = doc_by_id[doc_ids[doc_index]]
            text = (
                f"{document.get('title', '')}. "
                f"{document.get('text', '')}"
            )
            query_ids.append(query_id)
            pairs.append((query, text))

    print(f"MiniLM 打分：{len(pairs)} 对（batch=64）...", flush=True)
    scores = []
    batch_size = 64
    for start in range(0, len(pairs), batch_size):
        batch = pairs[start : start + batch_size]
        scores.extend(
            model.predict(
                batch, batch_size=batch_size, show_progress_bar=False
            )
        )
        done = min(start + batch_size, len(pairs))
        if (start // batch_size + 1) % 200 == 0 or done == len(pairs):
            print(f"  {done}/{len(pairs)}", flush=True)
    result: dict[str, list[float]] = {}
    for query_id, score in zip(query_ids, scores):
        result.setdefault(query_id, []).append(float(score))
    return result


def add_score_feature(
    dataset: dict[str, dict], score_map: dict[str, list[float]]
) -> None:
    for query_id, record in dataset.items():
        scores = np.asarray(score_map[query_id], dtype=np.float32)
        if len(scores) != len(record["features"]):
            raise ValueError(f"{query_id} 分数数量不匹配")
        record["features"] = np.column_stack([record["features"], scores])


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
    doc_by_id = {item["_id"]: item for item in corpus}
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

    print("=" * 84)
    print(f"BEIR SciFact：LambdaMART + MiniLM 特征（depth={DEPTH}）")
    print("=" * 84)
    print("构建 9 特征数据集...")
    fit_data = build_dataset(
        fit_ids, queries, train_qrels, doc_ids, bm25, doc_vectors,
        query_vectors, title_tokens, text_tokens, candidates=DEPTH,
    )
    validation_data = build_dataset(
        validation_ids, queries, train_qrels, doc_ids, bm25, doc_vectors,
        query_vectors, title_tokens, text_tokens, candidates=DEPTH,
    )
    test_data = build_dataset(
        sorted(test_qrels), queries, test_qrels, doc_ids, bm25, doc_vectors,
        query_vectors, title_tokens, text_tokens, candidates=DEPTH,
    )

    if SCORE_CACHE.exists():
        print(f"加载 MiniLM 分数缓存：{SCORE_CACHE.name}")
        score_map = json.loads(SCORE_CACHE.read_text(encoding="utf-8"))
    else:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        model = CrossEncoder(RERANKER_MODEL, max_length=512, device=device)
        all_data = {**fit_data, **validation_data, **test_data}
        score_map = score_candidates(
            all_data, queries, doc_by_id, doc_ids, model
        )
        SCORE_CACHE.write_text(
            json.dumps(score_map, ensure_ascii=False), encoding="utf-8"
        )
        print(f"分数缓存已保存：{SCORE_CACHE.name}")

    add_score_feature(fit_data, score_map)
    add_score_feature(validation_data, score_map)
    add_score_feature(test_data, score_map)
    feature_names = FEATURE_NAMES + ["minilm_score"]

    fit_features, fit_labels, fit_groups = flatten_dataset(fit_data)
    val_features, val_labels, val_groups = flatten_dataset(validation_data)
    fit_labels = fit_labels.astype(int)
    val_labels = val_labels.astype(int)
    print(
        f"训练样本 {len(fit_labels)}，正例 {int(fit_labels.sum())}"
        f"（{fit_labels.mean():.1%}），特征数 {fit_features.shape[1]}"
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
    model = lgb.train(
        params,
        train_set,
        num_boost_round=400,
        valid_sets=[validation_set],
        valid_names=["validation"],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )

    metrics = evaluate_lambdamart(test_data, test_qrels, doc_ids, model)

    # baseline hybrid top-10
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

    print("\n" + "=" * 84)
    print(f"test 评测（depth={DEPTH}）")
    print("=" * 84)
    print(f"{'方案':<30} {'nDCG@10':>9} {'MRR@10':>9} {'Recall@10':>10}")
    print("-" * 62)
    print(
        f"{'Hybrid top-10':<30} {baseline['nDCG@10']:>8.4f} "
        f"{baseline['MRR@10']:>8.4f} {baseline['Recall@10']:>9.4f}"
    )
    base9 = NINE_FEATURE_Ndcg.get(DEPTH, 0.7485)
    print(
        f"{'LambdaMART (9 features)':<30} {base9:>8.4f} "
        f"{'':>8} {'':>9}"
    )
    print(
        f"{'LambdaMART + MiniLM score':<30} {metrics['nDCG@10']:>8.4f} "
        f"{metrics['MRR@10']:>8.4f} {metrics['Recall@10']:>9.4f}"
    )
    print(
        f"\n相对 Hybrid：{metrics['nDCG@10'] - baseline['nDCG@10']:+.4f}；"
        f"相对 9 特征 LambdaMART：{metrics['nDCG@10'] - base9:+.4f}"
    )
    print(
        f"最佳迭代：{model.best_iteration}，validation nDCG@10="
        f"{model.best_score['validation']['ndcg@10']:.4f}"
    )

    importance = model.feature_importance(importance_type="gain")
    print("\n特征重要性（gain）：")
    for name, value in sorted(
        zip(feature_names, importance), key=lambda item: item[1], reverse=True
    ):
        print(f"  {name:<16} {value:.1f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(MODEL_PATH))
    print(f"\n模型已保存：{MODEL_PATH}")

    print(
        "\n说明：\n"
        "1. MiniLM 单独 rerank 会伤 Hybrid，但作为特征可能帮助 LTR；\n"
        "2. 分数只对当前候选池计算，不改变候选池；\n"
        "3. train/validation/test 严格分离，validation 只用于 early stopping；\n"
        "4. MiniLM 领域不匹配，换 BGE/领域微调特征可能更好；\n"
        "5. 特征重要性可以看模型是否真的使用了 minilm_score。"
    )


if __name__ == "__main__":
    main()
