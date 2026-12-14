"""Lesson 06：标准检索评测 —— BEIR 风格的 qrels / run / nDCG

前面的 hit@k / MRR 是自建指标。工业界更常见的是 BEIR 风格协议：

- corpus.jsonl：文档集合（_id + text/title）
- queries.jsonl：查询集合（_id + text）
- qrels.tsv：相关性标注（query-id, corpus-id, score）
- run.trec：系统输出（query-id Q0 doc-id rank score run-name）

本课把 16 篇语料切成 57 个块，构造一个“迷你 BEIR”：
1. 块级评测：每个块是一个文档，qrels 标到包含 gold 文本的块
2. 文档级评测：把块分数聚合回来源文档，观察粒度对结论的影响
3. 比较 BM25 / Dense / Hybrid，输出 nDCG@10、Recall@10、MAP、MRR@10

说明：这是教学用迷你集，不能和公开 BEIR 榜单直接比较；
但格式、指标和坑是一样的。

运行：
    uv run python 06_standard_retrieval_eval.py
"""

import json
import math
from pathlib import Path

import numpy as np

from dense_retrieval import QUERY_INSTRUCTION, build_or_load_index, embed_texts
from rag_common import BASE_DIR, BM25, load_chunks, load_eval, tokenize

WORKSPACE = BASE_DIR / "workspace" / "lesson06"
BEIR_DIR = WORKSPACE / "beir_mini"
RUN_DIR = WORKSPACE / "runs"

TOP_K = 10
CANDIDATES = 50
RRF_K = 60


# ---------- 迷你 BEIR 数据 ----------
def doc_id_for(index: int) -> str:
    return f"c{index:03d}"


def build_beir_mini(
    chunks: list[dict], eval_set: list[dict]
) -> tuple[list[dict], dict[str, set[str]], dict[str, dict]]:
    queries = []
    qrels: dict[str, set[str]] = {}
    query_meta: dict[str, dict] = {}

    for number, item in enumerate(eval_set, 1):
        query_id = f"q{number:02d}"
        queries.append({"_id": query_id, "text": item["query"]})
        query_meta[query_id] = item

        relevant = {
            doc_id_for(index)
            for index, chunk in enumerate(chunks)
            if chunk["source"] == item["source"]
            and item.get("gold", "") in chunk["text"]
        }
        qrels[query_id] = relevant

    BEIR_DIR.mkdir(parents=True, exist_ok=True)
    with open(BEIR_DIR / "corpus.jsonl", "w", encoding="utf-8") as handle:
        for index, chunk in enumerate(chunks):
            record = {
                "_id": doc_id_for(index),
                "title": f"{chunk['source']} / {chunk['heading']}",
                "text": chunk["text"],
                "source": chunk["source"],
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    with open(BEIR_DIR / "queries.jsonl", "w", encoding="utf-8") as handle:
        for query in queries:
            handle.write(json.dumps(query, ensure_ascii=False) + "\n")

    with open(BEIR_DIR / "qrels.tsv", "w", encoding="utf-8") as handle:
        for query_id, relevant in qrels.items():
            for doc_id in sorted(relevant):
                handle.write(f"{query_id}\t{doc_id}\t1\n")

    return queries, qrels, query_meta


# ---------- 指标 ----------
def dcg(gains: list[float]) -> float:
    return sum(
        (2**gain - 1) / math.log2(rank + 1)
        for rank, gain in enumerate(gains, 1)
    )


def ndcg_at_k(
    ranked_ids: list[str], relevant: set[str], k: int = TOP_K
) -> float:
    if not relevant:
        return 0.0
    gains = [1.0 if doc_id in relevant else 0.0 for doc_id in ranked_ids[:k]]
    ideal = [1.0] * min(len(relevant), k)
    denominator = dcg(ideal)
    return dcg(gains) / denominator if denominator else 0.0


def recall_at_k(
    ranked_ids: list[str], relevant: set[str], k: int = TOP_K
) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked_ids[:k]) & relevant) / len(relevant)


def average_precision(ranked_ids: list[str], relevant: set[str]) -> float:
    if not relevant:
        return 0.0
    hits = 0
    score = 0.0
    for rank, doc_id in enumerate(ranked_ids, 1):
        if doc_id not in relevant:
            continue
        hits += 1
        score += hits / rank
    return score / len(relevant)


def mrr_at_k(
    ranked_ids: list[str], relevant: set[str], k: int = TOP_K
) -> float:
    for rank, doc_id in enumerate(ranked_ids[:k], 1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def evaluate_run(
    run: dict[str, list[str]], qrels: dict[str, set[str]]
) -> tuple[dict[str, float], list[dict]]:
    rows = []
    for query_id, relevant in qrels.items():
        if not relevant:
            continue
        ranked_ids = run.get(query_id, [])
        rows.append(
            {
                "query_id": query_id,
                "nDCG@10": ndcg_at_k(ranked_ids, relevant),
                "Recall@10": recall_at_k(ranked_ids, relevant),
                "MAP": average_precision(ranked_ids, relevant),
                "MRR@10": mrr_at_k(ranked_ids, relevant),
            }
        )

    if not rows:
        return {"nDCG@10": 0.0, "Recall@10": 0.0, "MAP": 0.0, "MRR@10": 0.0}, []

    metrics = {
        key: sum(row[key] for row in rows) / len(rows)
        for key in ("nDCG@10", "Recall@10", "MAP", "MRR@10")
    }
    return metrics, rows


# ---------- 检索器 ----------
def rrf_fuse(
    rankings: list[list[tuple[float, int]]],
    weights: tuple[float, ...] = (2.0, 1.0),
) -> list[tuple[float, int]]:
    scores: dict[int, float] = {}
    for ranked, weight in zip(rankings, weights):
        for rank, (_, index) in enumerate(ranked, 1):
            scores[index] = scores.get(index, 0.0) + weight / (RRF_K + rank)
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [(score, index) for index, score in ordered]


def build_runs(
    chunks: list[dict], queries: list[dict], vectors: np.ndarray
) -> dict[str, dict[str, list[tuple[float, str]]]]:
    bm25 = BM25(
        [tokenize(chunk["text"]) + tokenize(chunk["heading"]) for chunk in chunks]
    )

    print(f"编码 {len(queries)} 条查询向量...")
    query_vectors = {
        query["text"]: embed_texts([QUERY_INSTRUCTION + query["text"]])[0]
        for query in queries
    }

    runs: dict[str, dict[str, list[tuple[float, str]]]] = {
        "bm25": {},
        "dense": {},
        "hybrid": {},
    }

    for query in queries:
        query_id = query["_id"]
        text = query["text"]

        bm25_ranked = bm25.top_k(text, len(chunks))
        dense_scores = vectors @ query_vectors[text]
        dense_order = np.argsort(-dense_scores)
        dense_ranked = [
            (float(dense_scores[index]), int(index)) for index in dense_order
        ]
        hybrid_ranked = rrf_fuse(
            [bm25.top_k(text, CANDIDATES), dense_ranked[:CANDIDATES]]
        )

        for name, ranked in (
            ("bm25", bm25_ranked),
            ("dense", dense_ranked),
            ("hybrid", hybrid_ranked),
        ):
            runs[name][query_id] = [
                (float(score), doc_id_for(index)) for score, index in ranked
            ]

    return runs


def write_run(
    path: Path, run: dict[str, list[tuple[float, str]]], run_name: str
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for query_id, ranked in run.items():
            for rank, (score, doc_id) in enumerate(ranked[:100], 1):
                handle.write(
                    f"{query_id} Q0 {doc_id} {rank} {score:.6f} {run_name}\n"
                )


# ---------- 文档级聚合 ----------
def aggregate_to_documents(
    ranking: list[tuple[float, str]], chunks: list[dict]
) -> list[tuple[float, str]]:
    best: dict[str, float] = {}
    for score, doc_id in ranking:
        index = int(doc_id[1:])
        source = chunks[index]["source"]
        if source not in best or score > best[source]:
            best[source] = score
    return sorted(
        ((score, source) for source, score in best.items()),
        key=lambda pair: pair[0],
        reverse=True,
    )


def main() -> None:
    chunks = load_chunks()
    eval_set = load_eval()
    vectors = build_or_load_index(chunks)

    queries, qrels, query_meta = build_beir_mini(chunks, eval_set)
    relevant_counts = [len(relevant) for relevant in qrels.values()]
    print("=" * 82)
    print("迷你 BEIR")
    print("=" * 82)
    print(f"语料：{len(chunks)} 个块（{len(set(c['source'] for c in chunks))} 篇文档）")
    print(f"查询：{len(queries)} 条")
    print(
        f"qrels：{sum(relevant_counts)} 个相关块，"
        f"每条查询 {min(relevant_counts)}-{max(relevant_counts)} 个"
    )
    print(f"文件：{BEIR_DIR.relative_to(BASE_DIR)}/")

    runs = build_runs(chunks, queries, vectors)
    for name, run in runs.items():
        write_run(RUN_DIR / f"{name}.trec", run, name)
    print(f"run 文件：{RUN_DIR.relative_to(BASE_DIR)}/")

    print("\n" + "=" * 82)
    print("块级评测（每个块是一个文档）")
    print("=" * 82)
    print(f"{'方法':<10} {'nDCG@10':>9} {'Recall@10':>11} {'MAP':>8} {'MRR@10':>9}")
    print("-" * 52)

    chunk_runs = {
        name: {
            query_id: [doc_id for _, doc_id in ranked]
            for query_id, ranked in run.items()
        }
        for name, run in runs.items()
    }
    for name in ("bm25", "dense", "hybrid"):
        metrics, _ = evaluate_run(chunk_runs[name], qrels)
        print(
            f"{name:<10} {metrics['nDCG@10']:>8.3f} {metrics['Recall@10']:>10.1%} "
            f"{metrics['MAP']:>8.3f} {metrics['MRR@10']:>9.3f}"
        )

    # 文档级 qrels：同一来源的多个块只算一个文档
    doc_qrels: dict[str, set[str]] = {}
    for query_id, relevant in qrels.items():
        doc_qrels[query_id] = {
            chunks[int(doc_id[1:])]["source"] for doc_id in relevant
        }

    doc_runs = {
        name: {
            query_id: [
                doc_id
                for _, doc_id in aggregate_to_documents(ranked, chunks)
            ]
            for query_id, ranked in run.items()
        }
        for name, run in runs.items()
    }

    print("\n" + "=" * 82)
    print("文档级评测（块分数按来源取 max 聚合）")
    print("=" * 82)
    print(f"{'方法':<10} {'nDCG@10':>9} {'Recall@10':>11} {'MAP':>8} {'MRR@10':>9}")
    print("-" * 52)
    for name in ("bm25", "dense", "hybrid"):
        metrics, _ = evaluate_run(doc_runs[name], doc_qrels)
        print(
            f"{name:<10} {metrics['nDCG@10']:>8.3f} {metrics['Recall@10']:>10.1%} "
            f"{metrics['MAP']:>8.3f} {metrics['MRR@10']:>9.3f}"
        )

    # 失败样本
    _, hybrid_rows = evaluate_run(chunk_runs["hybrid"], qrels)
    failures = [row for row in hybrid_rows if row["nDCG@10"] < 1.0]
    print("\nHybrid 块级未拿满 nDCG 的查询：")
    if not failures:
        print("  （无）")
    for row in failures:
        meta = query_meta[row["query_id"]]
        print(
            f"  {row['query_id']} {meta['query']} "
            f"（nDCG={row['nDCG@10']:.2f}, MRR={row['MRR@10']:.2f}）"
        )

    print(
        "\n说明：\n"
        "1. BEIR 的主流指标是 nDCG@10，另看 Recall@100 / MAP；\n"
        "2. 块级评测更严格，文档级评测会掩盖块内排序问题；\n"
        "3. 公开 BEIR/MTEB/KILT 不能直接和本迷你集比，"
        "语料、分块、qrels 粒度都不同；\n"
        "4. RAGAS 关注生成质量（context precision/recall、faithfulness），"
        "是下一课的内容；\n"
        "5. 小样本指标波动大，结论要配合置信区间和失败样本分析；\n"
        "6. 本迷你集每条查询只有一个相关块，因此 MAP 与 MRR 数值相同；"
        "多相关文档时两者才会分化。"
    )


if __name__ == "__main__":
    main()
