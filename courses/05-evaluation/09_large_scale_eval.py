"""Lesson 09：大规模合成评测 —— 从 16 条扩到 100+ 条

16 条人工 gold 查询太小，单条样本就能左右指标。
本课用 qwen3 从每个分块生成 2 个问题，构造 100+ 条合成评测集：

1. 生成问题并缓存到 workspace/lesson09/
2. BM25 / Dense / Hybrid 检索
3. hit@1 / hit@4 / MRR + bootstrap 95% CI
4. Hybrid vs BM25 / Dense 的配对 bootstrap 显著性
5. 与原始 16 条 gold 集对比
6. 检查合成问题的词面泄漏，并做 dev/test 切分

注意：合成问题来自语料本身，可能泄漏措辞，不能替代人工 qrels；
它适合做回归、鲁棒性检查和置信区间练习。

运行：
    uv run python 09_large_scale_eval.py
"""

import hashlib
import json
import random

import numpy as np

from dense_retrieval import QUERY_INSTRUCTION, build_or_load_index, embed_texts
from eval_utils import chat, parse_json
from rag_common import (
    BASE_DIR,
    BM25,
    load_chunks,
    load_eval,
    match_rank,
    tokenize,
)

WORKSPACE = BASE_DIR / "workspace" / "lesson09"
CACHE_PATH = WORKSPACE / "synthetic_queries.json"
PROMPT_VERSION = "synthetic-eval-v1"
MODEL_FOR_CACHE = "qwen3:8b"
QUESTIONS_PER_CHUNK = 2
TOP_K = 10
BOOTSTRAP = 1_000
RRF_K = 60


def generation_prompt(chunk: dict) -> str:
    return (
        "请根据下面的文档片段生成 2 个自然的中文问题。\n"
        "要求：\n"
        "1. 两个问题都能由片段回答；\n"
        "2. 尽量同义改写，不要照抄原句；\n"
        "3. 两个问题角度不同；\n"
        "4. 只输出 JSON 字符串数组，例如 "
        '["问题1", "问题2"]。\n\n'
        f"文档：{chunk['source']} / {chunk['heading']}\n"
        f"{chunk['text'][:700]}"
    )


def generate_for_chunk(chunk: dict) -> list[str]:
    text = chat(
        [
            {"role": "system", "content": "你是评测数据生成器，只输出 JSON 数组。 /no_think"},
            {"role": "user", "content": generation_prompt(chunk)},
        ],
        temperature=0.4,
        max_tokens=220,
    )
    data = parse_json(text)
    if not isinstance(data, list):
        return []
    questions = []
    for item in data:
        question = str(item).strip()
        if 8 <= len(question) <= 100 and question not in questions:
            questions.append(question)
    return questions[:QUESTIONS_PER_CHUNK]


def cache_fingerprint(chunks: list[dict]) -> str:
    return hashlib.sha256(
        (
            PROMPT_VERSION
            + MODEL_FOR_CACHE
            + "".join(chunk["text"] for chunk in chunks)
        ).encode("utf-8")
    ).hexdigest()[:12]


def load_or_generate(chunks: list[dict]) -> list[dict]:
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    fingerprint = cache_fingerprint(chunks)
    path = WORKSPACE / f"synthetic_{fingerprint}.json"

    if path.exists():
        print(f"加载合成查询缓存：{path.name}")
        return json.loads(path.read_text(encoding="utf-8"))

    print(f"为 {len(chunks)} 个分块生成问题（每块最多 {QUESTIONS_PER_CHUNK} 个）...")
    records = []
    for index, chunk in enumerate(chunks, 1):
        questions = generate_for_chunk(chunk)
        for question in questions:
            records.append(
                {
                    "query": question,
                    "chunk_index": index - 1,
                    "source": chunk["source"],
                    "heading": chunk["heading"],
                }
            )
        if index % 10 == 0 or index == len(chunks):
            print(f"  已处理 {index}/{len(chunks)}，累计 {len(records)} 条问题")

    # 去重：同一问题只保留第一次出现
    seen = set()
    unique = []
    for record in records:
        if record["query"] in seen:
            continue
        seen.add(record["query"])
        unique.append(record)

    path.write_text(
        json.dumps(unique, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"合成查询已保存：{path.name}  共 {len(unique)} 条")
    return unique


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


def rank_of_index(ranked: list[tuple[float, int]], gold_index: int) -> int | None:
    for rank, (_, index) in enumerate(ranked, 1):
        if index == gold_index:
            return rank
    return None


def metrics_from_ranks(ranks: list[int | None]) -> dict[str, float]:
    n = len(ranks)
    hit1 = sum(rank == 1 for rank in ranks) / n
    hit4 = sum(rank is not None and rank <= 4 for rank in ranks) / n
    mrr = sum(1.0 / rank for rank in ranks if rank) / n
    return {"hit@1": hit1, "hit@4": hit4, "MRR": mrr}


def build_rankings(
    chunks: list[dict],
    records: list[dict],
    vectors: np.ndarray,
) -> dict[str, list[int | None]]:
    bm25 = BM25(
        [tokenize(chunk["text"]) + tokenize(chunk["heading"]) for chunk in chunks]
    )
    print(f"编码 {len(records)} 条合成查询...")
    query_vectors = {
        record["query"]: embed_texts([QUERY_INSTRUCTION + record["query"]])[0]
        for record in records
    }

    rankings: dict[str, list[int | None]] = {
        "BM25": [],
        "Dense": [],
        "Hybrid": [],
    }

    for record in records:
        query = record["query"]
        gold = record["chunk_index"]

        bm25_ranked = bm25.top_k(query, len(chunks))
        dense_scores = vectors @ query_vectors[query]
        dense_order = np.argsort(-dense_scores)
        dense_ranked = [
            (float(dense_scores[index]), int(index)) for index in dense_order
        ]
        hybrid_ranked = rrf_fuse(
            [bm25.top_k(query, 20), dense_ranked[:20]]
        )

        rankings["BM25"].append(rank_of_index(bm25_ranked, gold))
        rankings["Dense"].append(rank_of_index(dense_ranked, gold))
        rankings["Hybrid"].append(rank_of_index(hybrid_ranked, gold))

    return rankings


def bootstrap_ci(
    ranks: list[int | None],
    metric: str,
    rng: random.Random,
    replicates: int = BOOTSTRAP,
) -> tuple[float, float]:
    values = []
    n = len(ranks)
    for _ in range(replicates):
        sample = [ranks[rng.randrange(n)] for _ in range(n)]
        values.append(metrics_from_ranks(sample)[metric])
    values.sort()
    return values[int(0.025 * replicates)], values[int(0.975 * replicates) - 1]


def paired_bootstrap(
    ranks_a: list[int | None],
    ranks_b: list[int | None],
    metric: str,
    rng: random.Random,
    replicates: int = BOOTSTRAP,
) -> tuple[float, float]:
    """返回 (差值点估计, 双侧 p 值)；b 相对 a。"""
    n = len(ranks_a)
    diffs = []
    for _ in range(replicates):
        indices = [rng.randrange(n) for _ in range(n)]
        sample_a = [ranks_a[i] for i in indices]
        sample_b = [ranks_b[i] for i in indices]
        diffs.append(
            metrics_from_ranks(sample_b)[metric]
            - metrics_from_ranks(sample_a)[metric]
        )
    diffs.sort()
    point = metrics_from_ranks(ranks_b)[metric] - metrics_from_ranks(ranks_a)[metric]
    lower = sum(diff <= 0 for diff in diffs) / replicates
    upper = sum(diff >= 0 for diff in diffs) / replicates
    p_value = min(1.0, 2 * min(lower, upper))
    return point, p_value


def lexical_containment(question: str, chunk_text: str) -> float:
    query_tokens = set(tokenize(question))
    chunk_tokens = set(tokenize(chunk_text))
    if not query_tokens:
        return 0.0
    return len(query_tokens & chunk_tokens) / len(query_tokens)


def evaluate_original(
    chunks: list[dict], vectors: np.ndarray
) -> dict[str, dict[str, float]]:
    eval_set = load_eval()
    bm25 = BM25(
        [tokenize(chunk["text"]) + tokenize(chunk["heading"]) for chunk in chunks]
    )
    query_vectors = {
        item["query"]: embed_texts([QUERY_INSTRUCTION + item["query"]])[0]
        for item in eval_set
    }

    ranks = {"BM25": [], "Dense": [], "Hybrid": []}
    for item in eval_set:
        query = item["query"]
        bm25_ranked = bm25.top_k(query, len(chunks))
        dense_scores = vectors @ query_vectors[query]
        dense_order = np.argsort(-dense_scores)
        dense_ranked = [
            (float(dense_scores[index]), int(index)) for index in dense_order
        ]
        hybrid_ranked = rrf_fuse(
            [bm25.top_k(query, 20), dense_ranked[:20]]
        )
        ranks["BM25"].append(match_rank(bm25_ranked, chunks, item))
        ranks["Dense"].append(match_rank(dense_ranked, chunks, item))
        ranks["Hybrid"].append(match_rank(hybrid_ranked, chunks, item))

    return {name: metrics_from_ranks(values) for name, values in ranks.items()}


def main() -> None:
    chunks = load_chunks()
    vectors = build_or_load_index(chunks)
    records = load_or_generate(chunks)
    rankings = build_rankings(chunks, records, vectors)

    rng = random.Random(2026)
    print("\n" + "=" * 86)
    print(f"合成评测（{len(records)} 条查询，bootstrap {BOOTSTRAP} 次）")
    print("=" * 86)
    print(
        f"{'方法':<8} {'hit@1':>7} {'hit@4':>7} {'MRR':>7} "
        f"{'hit@4 95% CI':>18} {'MRR 95% CI':>16}"
    )
    print("-" * 72)
    for name in ("BM25", "Dense", "Hybrid"):
        metrics = metrics_from_ranks(rankings[name])
        hit4_low, hit4_high = bootstrap_ci(rankings[name], "hit@4", rng)
        mrr_low, mrr_high = bootstrap_ci(rankings[name], "MRR", rng)
        print(
            f"{name:<8} {metrics['hit@1']:>6.1%} {metrics['hit@4']:>6.1%} "
            f"{metrics['MRR']:>7.3f} "
            f"[{hit4_low:>6.1%}, {hit4_high:>6.1%}] "
            f"[{mrr_low:>5.3f}, {mrr_high:>5.3f}]"
        )

    print("\n配对 bootstrap（相对 BM25）：")
    for name in ("Dense", "Hybrid"):
        for metric in ("hit@4", "MRR"):
            diff, p_value = paired_bootstrap(
                rankings["BM25"], rankings[name], metric, rng
            )
            print(
                f"  {name} {metric}: 差值 {diff:+.3f}，"
                f"p={p_value:.3f}"
            )

    original = evaluate_original(chunks, vectors)
    print("\n" + "=" * 86)
    print("原始 16 条 gold vs 合成查询")
    print("=" * 86)
    print(
        f"{'数据集':<18} {'样本数':>6} {'BM25 hit@4':>12} "
        f"{'Dense hit@4':>12} {'Hybrid hit@4':>13}"
    )
    print("-" * 66)
    synthetic_metrics = {
        name: metrics_from_ranks(rankings[name])
        for name in ("BM25", "Dense", "Hybrid")
    }
    print(
        f"{'原始 gold':<18} {16:>6} "
        f"{original['BM25']['hit@4']:>11.1%} "
        f"{original['Dense']['hit@4']:>11.1%} "
        f"{original['Hybrid']['hit@4']:>12.1%}"
    )
    print(
        f"{'合成':<18} {len(records):>6} "
        f"{synthetic_metrics['BM25']['hit@4']:>11.1%} "
        f"{synthetic_metrics['Dense']['hit@4']:>11.1%} "
        f"{synthetic_metrics['Hybrid']['hit@4']:>12.1%}"
    )

    containments = [
        lexical_containment(record["query"], chunks[record["chunk_index"]]["text"])
        for record in records
    ]
    average_containment = sum(containments) / len(containments)
    print(
        f"\n合成问题对 gold 块的词面包含率："
        f"mean={average_containment:.1%} "
        f"p95={sorted(containments)[int(len(containments) * 0.95) - 1]:.1%}"
    )
    print(
        "  包含率越高，合成问题越可能靠词面匹配，"
        "指标会偏乐观；应抽人工审核。"
    )

    # dev/test 切分：按 chunk_index 排序后每 4 条取 1 条做 test
    ordered = sorted(records, key=lambda record: record["chunk_index"])
    test_queries = {
        ordered[index]["query"] for index in range(0, len(ordered), 4)
    }
    test_ranks = {
        name: [
            rank
            for record, rank in zip(records, rankings[name])
            if record["query"] in test_queries
        ]
        for name in rankings
    }
    print("\ndev/test 切分（每 4 条取 1 条做 test）：")
    print(
        f"{'方法':<8} {'test 样本':>9} {'hit@4':>7} {'MRR':>7}"
    )
    print("-" * 36)
    for name in ("BM25", "Dense", "Hybrid"):
        metrics = metrics_from_ranks(test_ranks[name])
        print(
            f"{name:<8} {len(test_ranks[name]):>9} "
            f"{metrics['hit@4']:>6.1%} {metrics['MRR']:>7.3f}"
        )

    print(
        "\n说明：\n"
        "1. 合成集把样本从 16 扩到 100+，置信区间明显变窄；\n"
        "2. 但合成问题来自同一语料，可能泄漏措辞，指标偏乐观；\n"
        "3. 原始 gold 与合成集的绝对分数不可直接比较；\n"
        "4. 合成集适合回归、鲁棒性、显著性练习，不替代人工 qrels；\n"
        "5. 上线前仍要抽人工审核，并保留独立 test 集。"
    )


if __name__ == "__main__":
    main()
