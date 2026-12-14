"""BEIR SciFact：神经 cross-encoder rerank。

流程：
1. Hybrid 取 top-20 候选
2. 用 cross-encoder 给 (query, title+abstract) 打分
3. 重排取 top-10，比较 nDCG@10 / MRR@10 / Recall@10

默认模型：cross-encoder/ms-marco-MiniLM-L-6-v2
下载走 hf-mirror：
    HF_ENDPOINT=https://hf-mirror.com uv run python cross_encoder_rerank.py

运行：
    uv run python cross_encoder_rerank.py
"""

import json
import os
from pathlib import Path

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

BASE_DIR = Path(__file__).resolve().parent
EMBED_PATH = BASE_DIR / "workspace" / "scifact_embeddings.npz"
RERANKER_MODEL = os.getenv(
    "RERANKER_MODEL", "BAAI/bge-reranker-base"
)
CACHE_PATH = (
    BASE_DIR
    / "workspace"
    / f"cross_encoder_scores_{RERANKER_MODEL.replace('/', '_')}.json"
)
TOP_K = 10
CANDIDATES = 20
RRF_K = 60
HYBRID_WEIGHTS = (1.0, 2.0)
BATCH_SIZE = 32


def hybrid_candidates(
    query: str,
    doc_vectors: np.ndarray,
    query_vector: np.ndarray,
    bm25: BM25,
    count: int,
) -> list[int]:
    bm25_scores = np.asarray(bm25.scores(tokenize(query)))
    bm25_order = np.argsort(-bm25_scores)
    dense_scores = doc_vectors @ query_vector
    dense_order = np.argsort(-dense_scores)

    fused: dict[int, float] = {}
    for order, weight in zip((bm25_order, dense_order), HYBRID_WEIGHTS):
        for rank, doc_index in enumerate(order, 1):
            fused[int(doc_index)] = fused.get(int(doc_index), 0.0) + (
                weight / (RRF_K + rank)
            )
    return [
        doc_index
        for doc_index, _ in sorted(
            fused.items(), key=lambda item: item[1], reverse=True
        )
    ][:count]


def main() -> None:
    if not EMBED_PATH.exists():
        raise SystemExit("请先运行 embed_scifact.py")

    corpus = load_jsonl(DATA_DIR / "corpus.jsonl")
    queries = {
        item["_id"]: item["text"]
        for item in load_jsonl(DATA_DIR / "queries.jsonl")
    }
    test_qrels = load_qrels(DATA_DIR / "qrels" / "test.tsv")

    doc_ids = [item["_id"] for item in corpus]
    doc_by_id = {item["_id"]: item for item in corpus}
    docs_tokens = [
        tokenize(f"{item.get('title', '')} {item.get('text', '')}")
        for item in corpus
    ]
    bm25 = BM25(docs_tokens, 1.2, 0.5)

    data = np.load(EMBED_PATH)
    if [str(item) for item in data["doc_ids"]] != doc_ids:
        raise SystemExit("向量缓存与 corpus 顺序不一致")
    doc_vectors = data["doc_vectors"]
    query_vectors = {
        str(query_id): vector
        for query_id, vector in zip(data["query_ids"], data["query_vectors"])
    }

    cache: dict[str, list[list[float | str]]] = {}
    if CACHE_PATH.exists():
        cached = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        if cached.get("model") == RERANKER_MODEL:
            cache = cached.get("scores", {})
            print(f"加载 cross-encoder 缓存：{len(cache)} 条查询")

    query_ids = sorted(test_qrels)
    if any(query_id not in cache for query_id in query_ids):
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"加载 cross-encoder：{RERANKER_MODEL}（device={device}）")
        model = CrossEncoder(RERANKER_MODEL, max_length=512, device=device)
    else:
        model = None
    baseline_ndcg = []
    baseline_mrr = []
    baseline_recall = []
    rerank_ndcg = []
    rerank_mrr = []
    rerank_recall = []

    for index, query_id in enumerate(query_ids, 1):
        query = queries[query_id]
        relevant = test_qrels[query_id]
        candidate_indices = hybrid_candidates(
            query,
            doc_vectors,
            query_vectors[query_id],
            bm25,
            CANDIDATES,
        )
        baseline_ids = [doc_ids[item] for item in candidate_indices[:TOP_K]]
        baseline_ndcg.append(ndcg_at_k(baseline_ids, relevant))
        baseline_mrr.append(mrr_at_k(baseline_ids, relevant))
        baseline_recall.append(recall_at_k(baseline_ids, relevant, k=TOP_K))

        if query_id not in cache:
            pairs = []
            for doc_index in candidate_indices:
                document = doc_by_id[doc_ids[doc_index]]
                text = (
                    f"{document.get('title', '')}. "
                    f"{document.get('text', '')}"
                )
                pairs.append((query, text))
            scores = model.predict(
                pairs,
                batch_size=BATCH_SIZE,
                show_progress_bar=False,
            )
            cache[query_id] = [
                [doc_ids[doc_index], float(score)]
                for doc_index, score in zip(candidate_indices, scores)
            ]
            if index % 25 == 0 or index == len(query_ids):
                print(f"  {index}/{len(query_ids)}")

        scored = sorted(
            cache[query_id], key=lambda item: item[1], reverse=True
        )
        reranked_ids = [str(item[0]) for item in scored[:TOP_K]]
        rerank_ndcg.append(ndcg_at_k(reranked_ids, relevant))
        rerank_mrr.append(mrr_at_k(reranked_ids, relevant))
        rerank_recall.append(recall_at_k(reranked_ids, relevant, k=TOP_K))

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(
        json.dumps(
            {"model": RERANKER_MODEL, "scores": cache}, ensure_ascii=False
        ),
        encoding="utf-8",
    )

    n = len(test_qrels)
    print("\n" + "=" * 78)
    print(f"SciFact cross-encoder rerank（{n} 条 test 查询，top-{TOP_K}）")
    print("=" * 78)
    print(f"{'方案':<28} {'nDCG@10':>9} {'MRR@10':>9} {'Recall@10':>10}")
    print("-" * 60)
    print(
        f"{'Hybrid':<28} {sum(baseline_ndcg) / n:>8.4f} "
        f"{sum(baseline_mrr) / n:>8.4f} "
        f"{sum(baseline_recall) / n:>9.4f}"
    )
    print(
        f"{'Hybrid + cross-encoder':<28} {sum(rerank_ndcg) / n:>8.4f} "
        f"{sum(rerank_mrr) / n:>8.4f} "
        f"{sum(rerank_recall) / n:>9.4f}"
    )
    print(
        f"\nnDCG@10 差值："
        f"{sum(rerank_ndcg) / n - sum(baseline_ndcg) / n:+.4f}"
    )

    print(
        "\n说明：\n"
        "1. 只重排 Hybrid top-20，无法召回候选外文档；\n"
        "2. cross-encoder 在 MPS/CPU 上跑，比 LLM listwise 便宜；\n"
        "3. 结果缓存到 workspace/，避免重复推理；\n"
        "4. 换更大 reranker（BGE）可能更强，但推理更慢；\n"
        "5. 生产要算 rerank 延迟/成本，并做候选深度调参。"
    )


if __name__ == "__main__":
    main()
