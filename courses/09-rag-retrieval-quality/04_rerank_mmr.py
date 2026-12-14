"""Lesson 04：重排与上下文选择 —— LLM rerank、MMR、self-query

三件事：
1. LLM rerank：对 dense top-8 做 listwise 重排，比较重排前后的 hit/MRR
2. MMR：在相关性与多样性之间权衡，观察 hit@4 与来源多样性的变化
3. self-query：从自然语言中抽取 metadata filter，先过滤再检索

说明：
- 本课用本地 qwen3:8b 充当 reranker / query analyzer，不额外下载模型；
- 生产环境常用 cross-encoder（如 bge-reranker）做 pointwise/pairwise 重排，
  本课重点在流程与评测，而不是追求最强模型。

运行：
    uv run python 04_rerank_mmr.py
"""

import json
import os
import re
import time

import numpy as np

from dense_retrieval import (
    QUERY_INSTRUCTION,
    build_or_load_index,
    client,
    embed_texts,
)
from rag_common import DATA_DIR, load_chunks, load_eval, match_rank, tokenize

LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
RERANK_TOP_N = 8
MMR_POOL = 20
MMR_K = 6

# 带明确 metadata 约束的查询：用来演示 self-query
SELF_QUERY_CASES = [
    {
        "query": "在《BM25》那篇文档里，k1 和 b 分别控制什么？",
        "source": "07-bm25.md",
        "gold": "k1 控制词频增益何时饱和",
    },
    {
        "query": "《向量索引》那篇提到的 HNSW 和 FAISS 是做什么的？",
        "source": "08-vector-index.md",
        "gold": "近似最近邻（ANN）",
    },
    {
        "query": "关于 MCP 核心概念的那篇文档怎么说？",
        "source": "12-mcp.md",
        "gold": "工具（Tools）",
    },
    {
        "query": "在讲本地模型量化的文档里，Q4_K_M 是什么意思？",
        "source": "15-local-models.md",
        "gold": "4 bit 附近做混合量化",
    },
]


# ---------- 基础工具 ----------
def doc_titles() -> dict[str, str]:
    titles = {}
    for path in sorted(DATA_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = next(
            (
                line.lstrip("# ").strip()
                for line in text.splitlines()
                if line.startswith("# ")
            ),
            path.stem,
        )
        titles[path.name] = title
    return titles


def fallback_source(query: str, titles: dict[str, str]) -> str | None:
    """LLM 没抽出 source 时，用标题/文件名的词面重合兜底。"""
    query_tokens = set(tokenize(query))
    scores = []
    for source, title in titles.items():
        source_tokens = set(tokenize(title + " " + source))
        scores.append((len(query_tokens & source_tokens), source))
    scores.sort(reverse=True)

    best_score, best_source = scores[0]
    second_score = scores[1][0] if len(scores) > 1 else 0
    if best_score >= 2 or (best_score >= 1 and best_score - second_score >= 1):
        return best_source
    return None


def source_precision_at_k(
    ranking: list[int], chunks: list[dict], source: str, k: int = 4
) -> float:
    top = ranking[:k]
    if not top:
        return 0.0
    return sum(1 for index in top if chunks[index]["source"] == source) / len(top)


def encode_queries(queries: list[str]) -> dict[str, np.ndarray]:
    vectors = {}
    for index, query in enumerate(queries, 1):
        vectors[query] = embed_texts([QUERY_INSTRUCTION + query])[0]
        if index % 5 == 0 or index == len(queries):
            print(f"  已编码查询 {index}/{len(queries)}")
    return vectors


def dense_ranking(query_vector: np.ndarray, vectors: np.ndarray) -> list[int]:
    scores = vectors @ query_vector
    return [int(index) for index in np.argsort(-scores)]


def compute_metrics(
    rankings: list[tuple[dict, list[int]]], chunks: list[dict]
) -> tuple[float, float, float]:
    hit1 = hit4 = 0
    mrr = 0.0
    for item, ranking in rankings:
        rank = match_rank([(0.0, idx) for idx in ranking], chunks, item)
        if rank:
            hit1 += rank == 1
            hit4 += rank <= 4
            mrr += 1.0 / rank
    n = len(rankings)
    return hit1 / n, hit4 / n, mrr / n


# ---------- LLM rerank ----------
def parse_ranking(content: str, candidate_count: int) -> list[int]:
    """从 LLM 输出中解析候选编号，返回 0-based 顺序。"""
    match = re.search(r"\[[^\]]*\]", content)
    numbers = re.findall(r"\d+", match.group(0) if match else content)

    order: list[int] = []
    for number in numbers:
        index = int(number) - 1
        if 0 <= index < candidate_count and index not in order:
            order.append(index)
    for index in range(candidate_count):
        if index not in order:
            order.append(index)
    return order


def rerank_with_llm(
    query: str, candidate_ids: list[int], chunks: list[dict]
) -> tuple[list[int], float, dict]:
    entries = []
    for position, chunk_id in enumerate(candidate_ids, 1):
        chunk = chunks[chunk_id]
        text = chunk["text"].replace("\n", " ")[:180]
        entries.append(
            f"[{position}] 来源：{chunk['source']} / {chunk['heading']}\n{text}"
        )

    prompt = (
        f"问题：{query}\n\n"
        "候选片段：\n\n"
        + "\n\n".join(entries)
        + "\n\n请按与问题的相关性从高到低排序，"
        "只输出候选编号的 JSON 数组，例如 [3, 1, 8, 2]。"
        "不要解释，不要输出其他文字。"
    )

    started = time.perf_counter()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": "你是检索结果重排器，只输出 JSON 数组。 /no_think",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
        max_tokens=200,
    )
    latency = time.perf_counter() - started
    content = (response.choices[0].message.content or "").strip()
    order = parse_ranking(content, len(candidate_ids))
    reranked = [candidate_ids[index] for index in order]

    usage = {
        "prompt": getattr(response.usage, "prompt_tokens", 0) or 0,
        "completion": getattr(response.usage, "completion_tokens", 0) or 0,
    }
    return reranked, latency, usage


def evaluate_rerank(
    chunks: list[dict],
    vectors: np.ndarray,
    eval_set: list[dict],
    query_vectors: dict[str, np.ndarray],
) -> None:
    baseline_rankings = []
    reranked_rankings = []
    rows = []
    latencies = []
    prompt_tokens = completion_tokens = 0

    for item in eval_set:
        query = item["query"]
        ranking = dense_ranking(query_vectors[query], vectors)
        top_candidates = ranking[:RERANK_TOP_N]

        reranked_top, latency, usage = rerank_with_llm(query, top_candidates, chunks)
        rerank_set = set(reranked_top)
        reranked_full = reranked_top + [
            chunk_id for chunk_id in ranking if chunk_id not in rerank_set
        ]

        before = match_rank(
            [(0.0, idx) for idx in ranking], chunks, item
        )
        after = match_rank(
            [(0.0, idx) for idx in reranked_full], chunks, item
        )
        baseline_rankings.append((item, ranking))
        reranked_rankings.append((item, reranked_full))
        rows.append((query, before, after))
        latencies.append(latency)
        prompt_tokens += usage["prompt"]
        completion_tokens += usage["completion"]

    base_hit1, base_hit4, base_mrr = compute_metrics(baseline_rankings, chunks)
    new_hit1, new_hit4, new_mrr = compute_metrics(reranked_rankings, chunks)

    print("\n" + "=" * 88)
    print("A. LLM rerank：dense top-8 交给 qwen3 重排")
    print("=" * 88)
    print(f"{'方案':<16} {'hit@1':>8} {'hit@4':>8} {'MRR':>8}")
    print("-" * 44)
    print(f"{'dense':<16} {base_hit1:>7.1%} {base_hit4:>7.1%} {base_mrr:>8.3f}")
    print(f"{'dense + rerank':<16} {new_hit1:>7.1%} {new_hit4:>7.1%} {new_mrr:>8.3f}")
    print(
        f"\n平均延迟 {sum(latencies) / len(latencies):.2f}s/query，"
        f"tokens: prompt≈{prompt_tokens} completion≈{completion_tokens}"
    )

    improved = [(q, b, a) for q, b, a in rows if b != a]
    print("\n排名发生变化的查询：")
    if not improved:
        print("  （没有变化）")
    for query, before, after in improved:
        print(f"  {query}")
        print(f"    gold rank: {before} -> {after}")


# ---------- MMR ----------
def mmr_select(
    query_vector: np.ndarray,
    candidate_ids: list[int],
    vectors: np.ndarray,
    k: int,
    lambda_: float,
) -> list[int]:
    candidate_ids = list(candidate_ids)
    relevance = vectors[candidate_ids] @ query_vector
    remaining = set(range(len(candidate_ids)))
    selected_positions: list[int] = []

    while remaining and len(selected_positions) < k:
        best_position = None
        best_score = -1e9
        for position in remaining:
            redundancy = 0.0
            if selected_positions:
                redundancy = max(
                    float(vectors[candidate_ids[position]] @ vectors[candidate_ids[s]])
                    for s in selected_positions
                )
            score = lambda_ * float(relevance[position]) - (
                1 - lambda_
            ) * redundancy
            if score > best_score:
                best_score = score
                best_position = position
        selected_positions.append(int(best_position))
        remaining.remove(best_position)

    return [candidate_ids[position] for position in selected_positions]


def ranking_diversity(
    ranking: list[int], chunks: list[dict], vectors: np.ndarray
) -> tuple[float, float]:
    sources = {chunks[index]["source"] for index in ranking}
    diversity = len(sources) / len(ranking)
    pairwise = []
    for i in range(len(ranking)):
        for j in range(i + 1, len(ranking)):
            pairwise.append(float(vectors[ranking[i]] @ vectors[ranking[j]]))
    redundancy = sum(pairwise) / len(pairwise) if pairwise else 0.0
    return diversity, redundancy


def evaluate_mmr(
    chunks: list[dict],
    vectors: np.ndarray,
    eval_set: list[dict],
    query_vectors: dict[str, np.ndarray],
) -> None:
    print("\n" + "=" * 88)
    print("B. MMR：在 dense top-20 中选出 6 条，λ 越小越强调多样性")
    print("=" * 88)

    configurations: list[tuple[str, float | None]] = [
        ("dense top-6", None),
        ("MMR λ=0.9", 0.9),
        ("MMR λ=0.7", 0.7),
        ("MMR λ=0.5", 0.5),
    ]

    print(
        f"{'方案':<14} {'hit@4':>7} {'MRR':>7} "
        f"{'来源多样性':>10} {'平均相似度':>10}"
    )
    print("-" * 56)

    for name, lambda_ in configurations:
        rankings = []
        diversities = []
        redundancies = []
        for item in eval_set:
            query = item["query"]
            query_vector = query_vectors[query]
            dense = dense_ranking(query_vector, vectors)
            if lambda_ is None:
                ranking = dense[:MMR_K]
            else:
                ranking = mmr_select(
                    query_vector, dense[:MMR_POOL], vectors, MMR_K, lambda_
                )
            rankings.append((item, ranking))
            diversity, redundancy = ranking_diversity(ranking, chunks, vectors)
            diversities.append(diversity)
            redundancies.append(redundancy)

        hit1, hit4, mrr = compute_metrics(rankings, chunks)
        print(
            f"{name:<14} {hit4:>6.1%} {mrr:>7.3f} "
            f"{sum(diversities) / len(diversities):>9.1%} "
            f"{sum(redundancies) / len(redundancies):>10.3f}"
        )

    print(
        "\n说明：MMR 用「相关性 - 冗余度」做贪心选择；"
        "多样性上升通常伴随 hit@4 下降，需要按场景取舍。"
    )


# ---------- self-query ----------
def parse_self_query(content: str, titles: dict[str, str]) -> dict:
    match = re.search(r"\{.*\}", content, re.S)
    if not match:
        return {"source": None, "heading_contains": None}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"source": None, "heading_contains": None}

    title_to_source = {title: source for source, title in titles.items()}
    source = data.get("source")
    if isinstance(source, str):
        source = title_to_source.get(source, source)
        if source not in titles:
            source = None
    else:
        source = None

    heading = data.get("heading_contains")
    if not isinstance(heading, str) or not heading.strip():
        heading = None
    else:
        heading = heading.strip()

    return {"source": source, "heading_contains": heading}


def self_query_with_llm(
    query: str, titles: dict[str, str]
) -> tuple[dict, str, float]:
    catalog = "\n".join(
        f"- {source}：{title}" for source, title in titles.items()
    )
    prompt = (
        "可用文档（文件名：标题）：\n"
        f"{catalog}\n\n"
        f"用户问题：{query}\n\n"
        "请判断问题是否明确限定了某篇文档或某个章节。"
        "如果问题提到文档主题、标题、文件名或章节名，请选择最匹配的一项；"
        "只有确实没有任何限定时才填 null。"
        "输出 JSON："
        '{"source": "文件名或 null", "heading_contains": "章节关键词或 null"}。'
        "只输出 JSON，不要解释。"
    )

    started = time.perf_counter()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": "你是查询分析器，只输出 JSON 对象。 /no_think",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        max_tokens=150,
    )
    latency = time.perf_counter() - started
    content = (response.choices[0].message.content or "").strip()
    return parse_self_query(content, titles), content, latency


def evaluate_self_query(
    chunks: list[dict],
    vectors: np.ndarray,
    titles: dict[str, str],
) -> None:
    print("\n" + "=" * 88)
    print("C. self-query：从问题中抽取 source / heading 过滤条件")
    print("=" * 88)

    before_rankings = []
    after_rankings = []
    rows = []

    for case in SELF_QUERY_CASES:
        query_vector = embed_texts([QUERY_INSTRUCTION + case["query"]])[0]
        dense = dense_ranking(query_vector, vectors)

        extracted, raw, latency = self_query_with_llm(case["query"], titles)
        source = extracted["source"]
        heading = extracted["heading_contains"]

        fallback_used = False
        if source is None:
            source = fallback_source(case["query"], titles)
            fallback_used = source is not None

        candidates = list(range(len(chunks)))
        if source:
            candidates = [
                index for index in candidates if chunks[index]["source"] == source
            ]
        if heading:
            heading_filtered = [
                index for index in candidates if heading in chunks[index]["heading"]
            ]
            if heading_filtered:
                candidates = heading_filtered
            else:
                heading = None

        if not candidates:
            source = None
            heading = None
            candidates = list(range(len(chunks)))

        # 过滤后只在候选集内排序，保持其它块在后面的原顺序
        candidate_set = set(candidates)
        filtered_ranking = [index for index in dense if index in candidate_set]

        item = {
            "query": case["query"],
            "source": case["source"],
            "gold": case["gold"],
        }
        before_rank = match_rank(
            [(0.0, index) for index in dense], chunks, item
        )
        after_rank = match_rank(
            [(0.0, index) for index in filtered_ranking], chunks, item
        )
        before_rankings.append((item, dense))
        after_rankings.append((item, filtered_ranking))
        rows.append(
            {
                "query": case["query"],
                "source": source,
                "heading": heading,
                "candidates": len(candidates),
                "before": before_rank,
                "after": after_rank,
                "before_precision": source_precision_at_k(
                    dense, chunks, case["source"]
                ),
                "after_precision": source_precision_at_k(
                    filtered_ranking, chunks, case["source"]
                ),
                "latency": latency,
                "fallback": fallback_used,
                "raw": raw,
            }
        )

    base_hit1, base_hit4, base_mrr = compute_metrics(before_rankings, chunks)
    new_hit1, new_hit4, new_mrr = compute_metrics(after_rankings, chunks)
    base_precision = sum(row["before_precision"] for row in rows) / len(rows)
    new_precision = sum(row["after_precision"] for row in rows) / len(rows)
    base_candidates = len(chunks)
    new_candidates = sum(row["candidates"] for row in rows) / len(rows)

    print(
        f"{'方案':<14} {'hit@1':>7} {'hit@4':>7} {'MRR':>7} "
        f"{'source P@4':>11} {'平均候选数':>10}"
    )
    print("-" * 62)
    print(
        f"{'unfiltered':<14} {base_hit1:>6.1%} {base_hit4:>6.1%} {base_mrr:>7.3f} "
        f"{base_precision:>10.1%} {base_candidates:>10.1f}"
    )
    print(
        f"{'self-query':<14} {new_hit1:>6.1%} {new_hit4:>6.1%} {new_mrr:>7.3f} "
        f"{new_precision:>10.1%} {new_candidates:>10.1f}"
    )

    print("\n各查询：")
    for row in rows:
        print(f"  {row['query']}")
        fallback = "（词面兜底）" if row["fallback"] else ""
        print(
            f"    source={row['source']}{fallback} heading={row['heading']} "
            f"候选={row['candidates']} "
            f"gold rank {row['before']} -> {row['after']} "
            f"source P@4 {row['before_precision']:.0%} -> {row['after_precision']:.0%} "
            f"({row['latency']:.2f}s)"
        )
        if row["source"] is None:
            print(f"    未抽出有效过滤条件；原始输出：{row['raw'][:100]}")

    print(
        "\n说明：self-query 的收益不只是 hit@k，还包括缩小候选集、"
        "约束权限范围和降低后续 rerank 成本；过滤条件必须校验，避免抽错导致召回为 0。"
    )


def main() -> None:
    chunks = load_chunks()
    vectors = build_or_load_index(chunks)
    eval_set = load_eval()

    print("编码 16 条主评测查询...")
    query_vectors = encode_queries([item["query"] for item in eval_set])

    evaluate_rerank(chunks, vectors, eval_set, query_vectors)
    evaluate_mmr(chunks, vectors, eval_set, query_vectors)
    evaluate_self_query(chunks, vectors, doc_titles())

    print(
        "\n总结：\n"
        "1. rerank 只对召回池内的结果重排，召回不到的结果无法补救；\n"
        "2. MMR 用多样性换相关性，适合“给模型看多篇材料”的场景；\n"
        "3. self-query 把自然语言约束转成 metadata filter，"
        "适合文档/章节/时间/权限等结构化条件；\n"
        "4. 三者可以串联：self-query 过滤 -> dense 召回 -> rerank -> MMR。"
    )


if __name__ == "__main__":
    main()
