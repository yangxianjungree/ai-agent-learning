"""BEIR SciFact：BM25F 字段权重 + RM3 查询扩展。

- BM25F：title / text 两个字段，title 权重在 train 子集上调
- RM3：用 BM25 top-k 反馈文档扩展查询，alpha 在 train 子集上调
- 对比 BM25、BM25F、BM25+RM3、BM25F+RM3

运行：
    uv run python evaluate_bm25f_rm3.py
"""

import math
from collections import Counter, defaultdict
from pathlib import Path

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
BM25_CONFIG = (1.2, 0.5)


def bm25_term_score(bm25: BM25, term: str, index: int) -> float:
    idf = bm25.idf.get(term, 0.0)
    freq = bm25.term_freqs[index].get(term, 0)
    if idf == 0.0 or freq == 0:
        return 0.0
    denominator = freq + bm25.k1 * (
        1 - bm25.b + bm25.b * bm25.doc_lengths[index] / bm25.avg_len
    )
    return idf * (freq * (bm25.k1 + 1)) / denominator


class BM25F:
    def __init__(
        self,
        title_tokens: list[list[str]],
        text_tokens: list[list[str]],
        k1: float = 1.2,
        b: float = 0.5,
        title_weight: float = 2.0,
    ):
        self.k1 = k1
        self.b = b
        self.title_weight = title_weight
        self.title_tf = [Counter(tokens) for tokens in title_tokens]
        self.text_tf = [Counter(tokens) for tokens in text_tokens]
        self.title_len = [len(tokens) for tokens in title_tokens]
        self.text_len = [len(tokens) for tokens in text_tokens]
        self.n_docs = len(title_tokens)
        self.avg_title = sum(self.title_len) / max(1, self.n_docs)
        self.avg_text = sum(self.text_len) / max(1, self.n_docs)

        doc_freq: Counter[str] = Counter()
        for title, text in zip(self.title_tf, self.text_tf):
            doc_freq.update(set(title) | set(text))
        self.idf = {
            term: math.log(1 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in doc_freq.items()
        }

    def term_score(self, term: str, index: int) -> float:
        idf = self.idf.get(term, 0.0)
        if idf == 0.0:
            return 0.0
        title_tf = self.title_tf[index].get(term, 0)
        text_tf = self.text_tf[index].get(term, 0)
        if title_tf == 0 and text_tf == 0:
            return 0.0

        title_norm = title_tf / (
            1 - self.b + self.b * self.title_len[index] / self.avg_title
        )
        text_norm = text_tf / (
            1 - self.b + self.b * self.text_len[index] / self.avg_text
        )
        combined = self.title_weight * title_norm + text_norm
        return idf * (combined * (self.k1 + 1)) / (combined + self.k1)

    def scores(self, query_tokens: list[str]) -> list[float]:
        scores = [0.0] * self.n_docs
        for term in set(query_tokens):
            for index in range(self.n_docs):
                scores[index] += self.term_score(term, index)
        return scores

    def scores_weighted(self, weights: dict[str, float]) -> list[float]:
        scores = [0.0] * self.n_docs
        for term, weight in weights.items():
            for index in range(self.n_docs):
                scores[index] += weight * self.term_score(term, index)
        return scores


def rank_from_scores(scores: list[float], doc_ids: list[str]) -> list[str]:
    return [
        doc_ids[index]
        for index in sorted(
            range(len(scores)), key=scores.__getitem__, reverse=True
        )
    ]


def ranking_metrics(
    queries: dict[str, str],
    qrels: dict[str, dict[str, int]],
    ranking_fn,
) -> dict[str, float]:
    metrics = {"nDCG@10": [], "Recall@100": [], "MAP": [], "MRR@10": []}
    for query_id, relevant in qrels.items():
        if query_id not in queries:
            continue
        ranked = ranking_fn(query_id)
        metrics["nDCG@10"].append(ndcg_at_k(ranked, relevant))
        metrics["Recall@100"].append(recall_at_k(ranked, relevant))
        metrics["MAP"].append(average_precision(ranked, relevant))
        metrics["MRR@10"].append(mrr_at_k(ranked, relevant))
    return {
        name: sum(values) / len(values) if values else 0.0
        for name, values in metrics.items()
    }


def rm3_weights(
    query: str,
    scorer,
    term_score_fn,
    feedback_docs: int,
    feedback_terms: int,
    alpha: float,
) -> dict[str, float]:
    query_tokens = tokenize(query)
    scores = scorer.scores(query_tokens)
    top_indices = sorted(
        range(len(scores)), key=scores.__getitem__, reverse=True
    )[:feedback_docs]
    max_score = max((scores[index] for index in top_indices), default=0.0)

    term_weights: dict[str, float] = defaultdict(float)
    for index in top_indices:
        weight = math.exp(scores[index] - max_score)
        if hasattr(scorer, "text_tf"):
            term_freq = scorer.text_tf[index]
            length = max(1, scorer.text_len[index])
        else:
            term_freq = scorer.term_freqs[index]
            length = max(1, len(scorer.docs_tokens[index]))
        for term, freq in term_freq.items():
            term_weights[term] += weight * freq / length

    total = sum(term_weights.values())
    if total <= 0:
        unique = set(query_tokens)
        return {term: 1.0 / len(unique) for term in unique} if unique else {}

    top_terms = sorted(
        term_weights.items(), key=lambda item: item[1], reverse=True
    )[:feedback_terms]

    unique_query = set(query_tokens)
    weights = {
        term: (1 - alpha) / len(unique_query) for term in unique_query
    }
    for term, weight in top_terms:
        weights[term] = weights.get(term, 0.0) + alpha * weight / total
    return weights


def main() -> None:
    corpus = load_jsonl(DATA_DIR / "corpus.jsonl")
    queries = {
        item["_id"]: item["text"]
        for item in load_jsonl(DATA_DIR / "queries.jsonl")
    }
    test_qrels = load_qrels(DATA_DIR / "qrels" / "test.tsv")
    train_qrels = load_qrels(DATA_DIR / "qrels" / "train.tsv")
    tune_qrels = dict(list(train_qrels.items())[:120])

    doc_ids = [item["_id"] for item in corpus]
    title_tokens = [tokenize(item.get("title", "")) for item in corpus]
    text_tokens = [tokenize(item.get("text", "")) for item in corpus]
    combined_tokens = [
        title + text for title, text in zip(title_tokens, text_tokens)
    ]

    baseline = BM25(combined_tokens, BM25_CONFIG[0], BM25_CONFIG[1])

    print("=" * 82)
    print("BEIR SciFact：BM25F + RM3")
    print("=" * 82)
    print(f"corpus={len(corpus)}  test queries={len(test_qrels)}")

    print("\n" + "=" * 82)
    print("train 子集调 BM25F title 权重（nDCG@10）")
    print("=" * 82)
    best_title_weight = 1.0
    best_bm25f_score = -1.0
    for title_weight in (1.0, 2.0, 3.0, 5.0):
        bm25f = BM25F(
            title_tokens,
            text_tokens,
            k1=BM25_CONFIG[0],
            b=BM25_CONFIG[1],
            title_weight=title_weight,
        )
        metrics = ranking_metrics(
            queries,
            tune_qrels,
            lambda query_id, model=bm25f: rank_from_scores(
                model.scores(tokenize(queries[query_id])), doc_ids
            ),
        )
        print(
            f"  title_weight={title_weight:<4} "
            f"nDCG@10={metrics['nDCG@10']:.4f}"
        )
        if metrics["nDCG@10"] > best_bm25f_score:
            best_bm25f_score = metrics["nDCG@10"]
            best_title_weight = title_weight

    print(f"\n最佳 title_weight：{best_title_weight}")

    print("\n" + "=" * 82)
    print("train 子集调 RM3（BM25 反馈，nDCG@10）")
    print("=" * 82)
    rm3_grid = [
        (feedback_docs, feedback_terms, alpha)
        for feedback_docs in (5, 10)
        for feedback_terms in (5, 10)
        for alpha in (0.3, 0.5, 0.7)
    ]
    best_rm3 = None
    best_rm3_score = -1.0
    for feedback_docs, feedback_terms, alpha in rm3_grid:
        def rank(query_id, fd=feedback_docs, ft=feedback_terms, a=alpha):
            weights = rm3_weights(
                queries[query_id],
                baseline,
                lambda term, index: bm25_term_score(baseline, term, index),
                fd,
                ft,
                a,
            )
            scores = [
                sum(
                    weight * bm25_term_score(baseline, term, index)
                    for term, weight in weights.items()
                )
                for index in range(len(doc_ids))
            ]
            return rank_from_scores(scores, doc_ids)

        metrics = ranking_metrics(queries, tune_qrels, rank)
        print(
            f"  fb_docs={feedback_docs:<3} fb_terms={feedback_terms:<3} "
            f"alpha={alpha:<4} nDCG@10={metrics['nDCG@10']:.4f}"
        )
        if metrics["nDCG@10"] > best_rm3_score:
            best_rm3_score = metrics["nDCG@10"]
            best_rm3 = (feedback_docs, feedback_terms, alpha)

    assert best_rm3 is not None
    print(
        f"\n最佳 RM3：fb_docs={best_rm3[0]}, "
        f"fb_terms={best_rm3[1]}, alpha={best_rm3[2]}"
    )

    best_bm25f = BM25F(
        title_tokens,
        text_tokens,
        k1=BM25_CONFIG[0],
        b=BM25_CONFIG[1],
        title_weight=best_title_weight,
    )

    def bm25_rank(query_id: str) -> list[str]:
        return rank_from_scores(
            baseline.scores(tokenize(queries[query_id])), doc_ids
        )

    def bm25f_rank(query_id: str) -> list[str]:
        return rank_from_scores(
            best_bm25f.scores(tokenize(queries[query_id])), doc_ids
        )

    def rm3_rank(query_id: str) -> list[str]:
        weights = rm3_weights(
            queries[query_id],
            baseline,
            lambda term, index: bm25_term_score(baseline, term, index),
            best_rm3[0],
            best_rm3[1],
            best_rm3[2],
        )
        scores = [
            sum(
                weight * bm25_term_score(baseline, term, index)
                for term, weight in weights.items()
            )
            for index in range(len(doc_ids))
        ]
        return rank_from_scores(scores, doc_ids)

    def bm25f_rm3_rank(query_id: str) -> list[str]:
        weights = rm3_weights(
            queries[query_id],
            best_bm25f,
            lambda term, index: best_bm25f.term_score(term, index),
            best_rm3[0],
            best_rm3[1],
            best_rm3[2],
        )
        return rank_from_scores(
            best_bm25f.scores_weighted(weights), doc_ids
        )

    print("\n" + "=" * 82)
    print("test 评测")
    print("=" * 82)
    results = {
        "BM25": ranking_metrics(queries, test_qrels, bm25_rank),
        f"BM25F (title×{best_title_weight:g})": ranking_metrics(
            queries, test_qrels, bm25f_rank
        ),
        "BM25 + RM3": ranking_metrics(queries, test_qrels, rm3_rank),
        "BM25F + RM3": ranking_metrics(
            queries, test_qrels, bm25f_rm3_rank
        ),
    }
    print(
        f"{'方法':<24} {'nDCG@10':>9} {'Recall@100':>12} "
        f"{'MAP':>8} {'MRR@10':>9}"
    )
    print("-" * 68)
    for name, metrics in results.items():
        print(
            f"{name:<24} {metrics['nDCG@10']:>8.4f} "
            f"{metrics['Recall@100']:>11.4f} {metrics['MAP']:>8.4f} "
            f"{metrics['MRR@10']:>9.4f}"
        )

    print(
        "\n说明：\n"
        "1. BM25F 把 title 和 text 当两个字段，title 权重在 train 子集上调；\n"
        "2. RM3 用 BM25 top-k 反馈文档扩展查询，alpha 控制原查询/反馈词比例；\n"
        "3. 所有参数只在 train 子集上选，test 300 条只报告；\n"
        "4. 真实数据上，BM25F/RM3 不一定稳定超过强 Dense/Hybrid；\n"
        "5. 下一步可试 cross-encoder rerank、SPLADE、字段加权学习。"
    )


if __name__ == "__main__":
    main()
