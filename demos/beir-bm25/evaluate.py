"""在 BEIR SciFact 上评估 BM25。

流程：
1. 读取 corpus / queries / qrels
2. 在 train 子集上网格搜索 k1、b
3. 在 test 上报告 nDCG@10、Recall@100、MAP、MRR@10
4. 保存 TREC run 文件

运行：
    uv run python evaluate.py
"""

import json
import math
import re
import time
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "workspace" / "scifact"
RUN_PATH = BASE_DIR / "workspace" / "run_scifact_bm25.trec"

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "have", "in", "is", "it", "its", "of", "on", "or", "that",
    "the", "this", "to", "was", "were", "will", "with", "we", "our",
    "their", "they", "he", "she", "his", "her", "not", "no", "but",
    "if", "then", "than", "so", "such", "can", "may", "might", "should",
    "would", "could", "do", "does", "did", "into", "about", "over",
    "under", "between", "during", "before", "after", "above", "below",
    "up", "down", "out", "off", "again", "further", "once", "here",
    "there", "when", "where", "why", "how", "all", "any", "both",
    "each", "few", "more", "most", "other", "some", "only", "own",
    "same", "too", "very", "just", "now",
}

GRID = [
    (0.9, 0.4),
    (1.2, 0.5),
    (1.5, 0.75),
]


def tokenize(text: str) -> list[str]:
    return [
        token
        for token in TOKEN_PATTERN.findall(text.lower())
        if len(token) > 1 and token not in STOPWORDS
    ]


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3 or parts[0] == "query-id":
                continue
            query_id, doc_id, score = parts[0], parts[1], int(float(parts[2]))
            qrels.setdefault(query_id, {})[doc_id] = score
    return qrels


class BM25:
    def __init__(self, docs_tokens: list[list[str]], k1: float, b: float):
        self.k1 = k1
        self.b = b
        self.docs_tokens = docs_tokens
        self.n_docs = len(docs_tokens)
        self.avg_len = sum(len(doc) for doc in docs_tokens) / max(1, self.n_docs)
        self.doc_lengths = [len(doc) for doc in docs_tokens]
        self.term_freqs = [Counter(doc) for doc in docs_tokens]

        doc_freq: Counter[str] = Counter()
        for term_freq in self.term_freqs:
            doc_freq.update(term_freq.keys())
        self.idf = {
            term: math.log(1 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in doc_freq.items()
        }

    def scores(self, query_tokens: list[str]) -> list[float]:
        scores = [0.0] * self.n_docs
        for term in set(query_tokens):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for index, term_freq in enumerate(self.term_freqs):
                freq = term_freq.get(term, 0)
                if freq == 0:
                    continue
                denominator = freq + self.k1 * (
                    1 - self.b + self.b * self.doc_lengths[index] / self.avg_len
                )
                scores[index] += idf * (freq * (self.k1 + 1)) / denominator
        return scores


def dcg(gains: list[int]) -> float:
    return sum(
        (2**gain - 1) / math.log2(rank + 1)
        for rank, gain in enumerate(gains, 1)
    )


def ndcg_at_k(ranked: list[str], relevant: dict[str, int], k: int = 10) -> float:
    gains = [relevant.get(doc_id, 0) for doc_id in ranked[:k]]
    ideal = sorted(relevant.values(), reverse=True)[:k]
    denominator = dcg(ideal)
    return dcg(gains) / denominator if denominator else 0.0


def recall_at_k(ranked: list[str], relevant: dict[str, int], k: int = 100) -> float:
    return len(set(ranked[:k]) & set(relevant)) / len(relevant) if relevant else 0.0


def average_precision(ranked: list[str], relevant: dict[str, int]) -> float:
    if not relevant:
        return 0.0
    hits = 0
    total = 0.0
    for rank, doc_id in enumerate(ranked, 1):
        if doc_id not in relevant:
            continue
        hits += 1
        total += hits / rank
    return total / len(relevant)


def mrr_at_k(ranked: list[str], relevant: dict[str, int], k: int = 10) -> float:
    for rank, doc_id in enumerate(ranked[:k], 1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def evaluate(
    queries: dict[str, str],
    qrels: dict[str, dict[str, int]],
    doc_ids: list[str],
    bm25: BM25,
    top_k: int = 1000,
    collect_run: bool = False,
) -> tuple[dict[str, float], dict[str, list[tuple[float, str]]]]:
    metrics = {"nDCG@10": [], "Recall@100": [], "MAP": [], "MRR@10": []}
    run: dict[str, list[tuple[float, str]]] = {}

    for query_id, relevant in qrels.items():
        query = queries.get(query_id)
        if not query:
            continue
        scores = bm25.scores(tokenize(query))
        ranked_indices = sorted(
            range(len(doc_ids)), key=scores.__getitem__, reverse=True
        )[:top_k]
        ranked_ids = [doc_ids[index] for index in ranked_indices]
        metrics["nDCG@10"].append(ndcg_at_k(ranked_ids, relevant))
        metrics["Recall@100"].append(recall_at_k(ranked_ids, relevant))
        metrics["MAP"].append(average_precision(ranked_ids, relevant))
        metrics["MRR@10"].append(mrr_at_k(ranked_ids, relevant))
        if collect_run:
            run[query_id] = [
                (scores[index], doc_ids[index]) for index in ranked_indices
            ]

    averaged = {
        name: sum(values) / len(values) if values else 0.0
        for name, values in metrics.items()
    }
    return averaged, run


def main() -> None:
    if not (DATA_DIR / "corpus.jsonl").exists():
        raise SystemExit("请先运行 prepare_data.py 下载数据")

    corpus = load_jsonl(DATA_DIR / "corpus.jsonl")
    queries = {
        item["_id"]: item["text"]
        for item in load_jsonl(DATA_DIR / "queries.jsonl")
    }
    train_qrels = load_qrels(DATA_DIR / "qrels" / "train.tsv")
    test_qrels = load_qrels(DATA_DIR / "qrels" / "test.tsv")
    tune_qrels = dict(list(train_qrels.items())[:120])

    doc_ids = [item["_id"] for item in corpus]
    docs_tokens = [
        tokenize(f"{item.get('title', '')} {item.get('text', '')}")
        for item in corpus
    ]

    print("=" * 82)
    print("BEIR SciFact")
    print("=" * 82)
    print(f"corpus：{len(corpus)} 篇")
    print(f"queries：{len(queries)} 条")
    print(f"train qrels：{len(train_qrels)} 条查询")
    print(f"test qrels：{len(test_qrels)} 条查询")

    print("\n" + "=" * 82)
    print("train 子集网格搜索（nDCG@10）")
    print("=" * 82)
    best_config = None
    best_score = -1.0
    for k1, b in GRID:
        bm25 = BM25(docs_tokens, k1, b)
        metrics, _ = evaluate(queries, tune_qrels, doc_ids, bm25)
        print(
            f"  k1={k1:<4} b={b:<4} nDCG@10={metrics['nDCG@10']:.4f} "
            f"Recall@100={metrics['Recall@100']:.4f}"
        )
        if metrics["nDCG@10"] > best_score:
            best_score = metrics["nDCG@10"]
            best_config = (k1, b)

    assert best_config is not None
    print(f"\n最佳 train 子集配置：k1={best_config[0]}, b={best_config[1]}")

    print("\n" + "=" * 82)
    print("test 评测")
    print("=" * 82)
    bm25 = BM25(docs_tokens, best_config[0], best_config[1])
    started = time.perf_counter()
    metrics, run = evaluate(
        queries, test_qrels, doc_ids, bm25, collect_run=True
    )
    elapsed = time.perf_counter() - started

    print(f"{'指标':<14} {'值':>10}")
    print("-" * 28)
    for name in ("nDCG@10", "Recall@100", "MAP", "MRR@10"):
        print(f"{name:<14} {metrics[name]:>10.4f}")
    print(f"\n评测耗时：{elapsed:.2f}s")

    RUN_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RUN_PATH, "w", encoding="utf-8") as handle:
        for query_id, ranked in run.items():
            for rank, (score, doc_id) in enumerate(ranked, 1):
                handle.write(
                    f"{query_id} Q0 {doc_id} {rank} {score:.6f} beir-bm25\n"
                )
    print(f"run 文件：{RUN_PATH}")

    print(
        "\n说明：\n"
        "1. 这是真实 BEIR 数据，不是自建小语料；\n"
        "2. 分词只做小写 + 去停用词，没有 stemming，"
        "结果会和 BEIR 论文的 BM25 基线有差异；\n"
        "3. BEIR 论文 SciFact BM25 nDCG@10 约 0.665，"
        "可作为量级参考，不应逐位比较；\n"
        "4. train 子集调参、test 报告，避免在 test 上过拟合；\n"
        "5. 想进一步提升：stemming、字段权重、RM3、Dense/Hybrid。"
    )


if __name__ == "__main__":
    main()
