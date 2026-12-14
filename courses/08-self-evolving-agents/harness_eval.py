"""检索 harness 的评测：BM25 / Dense / Hybrid

把“harness 配置”当成可版本化的产物，用固定评测集比较不同配置。
配置示例：
    {"retriever": "bm25"}
    {"retriever": "hybrid", "top_k": 6, "rrf_weights": [2, 1]}
"""

import numpy as np

from dense_retrieval import QUERY_INSTRUCTION, build_or_load_index, embed_texts
from rag_common import BM25, load_chunks, load_eval, match_rank, tokenize

RRF_K = 60

CHUNKS = load_chunks()
VECTORS = build_or_load_index(CHUNKS)
BM25_INDEX = BM25(
    [tokenize(chunk["text"]) + tokenize(chunk["heading"]) for chunk in CHUNKS]
)
EVAL_SET = load_eval()
QUERY_VECTORS = {
    item["query"]: embed_texts([QUERY_INSTRUCTION + item["query"]])[0]
    for item in EVAL_SET
}


def bm25_ranked(query: str, k: int) -> list[tuple[float, int]]:
    return BM25_INDEX.top_k(query, k)


def dense_ranked(query: str, k: int) -> list[tuple[float, int]]:
    scores = VECTORS @ QUERY_VECTORS[query]
    order = np.argsort(-scores)[:k]
    return [(float(scores[idx]), int(idx)) for idx in order]


def rrf_fuse(
    rankings: list[list[tuple[float, int]]],
    top_n: int,
    weights: tuple[float, ...],
) -> list[tuple[float, int]]:
    scores: dict[int, float] = {}
    for ranked, weight in zip(rankings, weights):
        for rank, (_, idx) in enumerate(ranked, 1):
            scores[idx] = scores.get(idx, 0.0) + weight / (RRF_K + rank)
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [(score, idx) for idx, score in ordered[:top_n]]


def search_for(
    config: dict, query: str, k: int
) -> list[tuple[float, int]]:
    retriever = config.get("retriever", "bm25")
    if retriever == "bm25":
        return bm25_ranked(query, k)
    if retriever == "dense":
        return dense_ranked(query, k)
    if retriever == "hybrid":
        weights = tuple(config.get("rrf_weights", [1.0, 1.0]))
        if len(weights) != 2:
            raise ValueError("rrf_weights 必须是两个数")
        return rrf_fuse(
            [bm25_ranked(query, 10), dense_ranked(query, 10)], k, weights
        )
    raise ValueError(f"未知检索器：{retriever}")


def evaluate_config(config: dict) -> dict:
    hit1 = hit4 = 0
    mrr = 0.0
    for item in EVAL_SET:
        ranked = search_for(config, item["query"], len(CHUNKS))
        rank = match_rank(ranked, CHUNKS, item)
        if rank:
            hit1 += rank == 1
            hit4 += rank <= 4
            mrr += 1.0 / rank
    n = len(EVAL_SET)
    return {
        "hit@1": hit1 / n,
        "hit@4": hit4 / n,
        "MRR": mrr / n,
        "queries": n,
    }
