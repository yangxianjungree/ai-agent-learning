"""BEIR SciFact：用本地 qwen3 对 Hybrid top-10 做 listwise rerank。

流程：
1. 读取 Dense 向量缓存 + BM25，构造 Hybrid（RRF）top-10
2. 取 test 的前 40 条查询，让 qwen3 对 10 个候选做相关性排序
3. 比较 rerank 前后的 nDCG@10 / MRR@10
4. 结果缓存到 workspace/，避免重复调用

运行：
    uv run python llm_rerank.py
"""

import json
import os
import re
import time
import urllib.request
from pathlib import Path

import numpy as np

from evaluate import (
    BM25,
    DATA_DIR,
    load_jsonl,
    load_qrels,
    mrr_at_k,
    ndcg_at_k,
    tokenize,
)

BASE_DIR = Path(__file__).resolve().parent
EMBED_PATH = BASE_DIR / "workspace" / "scifact_embeddings.npz"
CACHE_PATH = BASE_DIR / "workspace" / "llm_rerank_cache.json"
OLLAMA_CHAT_URL = os.getenv(
    "OLLAMA_CHAT_URL", "http://localhost:11434/api/chat"
)
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
TOP_K = 10
N_QUERIES = 40
RRF_K = 60
HYBRID_WEIGHTS = (1.0, 2.0)


def ollama_chat(messages: list[dict]) -> str:
    body = json.dumps(
        {
            "model": LLM_MODEL,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 120},
        },
        ensure_ascii=False,
    ).encode("utf-8")
    request = urllib.request.Request(
        OLLAMA_CHAT_URL,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=300) as response:
        data = json.loads(response.read().decode("utf-8"))
    return (data.get("message") or {}).get("content", "")


def parse_order(text: str, count: int) -> list[int]:
    match = re.search(r"\[[^\]]*\]", text)
    numbers = re.findall(r"\d+", match.group(0) if match else text)
    order = []
    for number in numbers:
        index = int(number) - 1
        if 0 <= index < count and index not in order:
            order.append(index)
    for index in range(count):
        if index not in order:
            order.append(index)
    return order


def build_prompt(query: str, candidates: list[dict]) -> str:
    lines = []
    for index, candidate in enumerate(candidates, 1):
        title = candidate.get("title", "").strip()
        text = candidate.get("text", "").strip().replace("\n", " ")[:220]
        lines.append(f"[{index}] 标题：{title}\n摘要：{text}")
    return (
        "你是科学检索重排器。给定一个查询和 10 个候选摘要，"
        "请按与查询的相关性从高到低排序。\n"
        "只根据标题和摘要判断，不要引入外部知识。\n\n"
        f"查询：{query}\n\n"
        + "\n\n".join(lines)
        + "\n\n只输出候选编号的 JSON 数组，例如 [3, 1, 10, 2, ...]，"
        "不要解释。"
    )


def main() -> None:
    if not EMBED_PATH.exists():
        raise SystemExit("请先运行 embed_scifact.py")

    corpus = load_jsonl(DATA_DIR / "corpus.jsonl")
    queries = {
        item["_id"]: item["text"]
        for item in load_jsonl(DATA_DIR / "queries.jsonl")
    }
    test_qrels = load_qrels(DATA_DIR / "qrels" / "test.tsv")
    query_ids = sorted(test_qrels)[:N_QUERIES]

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

    cache: dict[str, list[int]] = {}
    if CACHE_PATH.exists():
        cached = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        if cached.get("model") == LLM_MODEL:
            cache = cached.get("orders", {})
            print(f"加载 rerank 缓存：{len(cache)} 条")

    baseline_ndcg = []
    baseline_mrr = []
    rerank_ndcg = []
    rerank_mrr = []
    started = time.perf_counter()

    for index, query_id in enumerate(query_ids, 1):
        query = queries[query_id]
        relevant = test_qrels[query_id]

        bm25_scores = bm25.scores(tokenize(query))
        bm25_order = sorted(
            range(len(doc_ids)), key=bm25_scores.__getitem__, reverse=True
        )
        dense_scores = doc_vectors @ query_vectors[query_id]
        dense_order = np.argsort(-dense_scores)

        fused: dict[int, float] = {}
        for order, weight in zip(
            (bm25_order, dense_order), HYBRID_WEIGHTS
        ):
            for rank, doc_index in enumerate(order, 1):
                fused[doc_index] = fused.get(doc_index, 0.0) + weight / (
                    RRF_K + rank
                )
        hybrid_indices = [
            doc_index
            for doc_index, _ in sorted(
                fused.items(), key=lambda item: item[1], reverse=True
            )
        ][:TOP_K]

        baseline_ids = [doc_ids[doc_index] for doc_index in hybrid_indices]
        baseline_ndcg.append(ndcg_at_k(baseline_ids, relevant))
        baseline_mrr.append(mrr_at_k(baseline_ids, relevant))

        if query_id not in cache:
            candidates = [doc_by_id[doc_ids[doc_index]] for doc_index in hybrid_indices]
            prompt = build_prompt(query, candidates)
            text = ollama_chat(
                [
                    {
                        "role": "system",
                        "content": "你是检索重排器，只输出 JSON 数组。 /no_think",
                    },
                    {"role": "user", "content": prompt},
                ]
            )
            order = parse_order(text, len(hybrid_indices))
            cache[query_id] = order
            if index % 5 == 0 or index == len(query_ids):
                print(
                    f"  {index}/{len(query_ids)}  "
                    f"已用 {time.perf_counter() - started:.1f}s"
                )

        order = cache[query_id]
        reranked_indices = [hybrid_indices[position] for position in order]
        reranked_ids = [doc_ids[doc_index] for doc_index in reranked_indices]
        rerank_ndcg.append(ndcg_at_k(reranked_ids, relevant))
        rerank_mrr.append(mrr_at_k(reranked_ids, relevant))

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(
        json.dumps({"model": LLM_MODEL, "orders": cache}, ensure_ascii=False),
        encoding="utf-8",
    )

    n = len(query_ids)
    print("\n" + "=" * 78)
    print(f"SciFact LLM rerank（前 {n} 条 test 查询，top-{TOP_K}）")
    print("=" * 78)
    print(f"{'方案':<22} {'nDCG@10':>9} {'MRR@10':>9}")
    print("-" * 44)
    print(
        f"{'Hybrid':<22} {sum(baseline_ndcg) / n:>8.4f} "
        f"{sum(baseline_mrr) / n:>8.4f}"
    )
    print(
        f"{'Hybrid + qwen3 rerank':<22} {sum(rerank_ndcg) / n:>8.4f} "
        f"{sum(rerank_mrr) / n:>8.4f}"
    )
    print(
        f"\nnDCG@10 差值："
        f"{sum(rerank_ndcg) / n - sum(baseline_ndcg) / n:+.4f}"
    )

    print(
        "\n说明：\n"
        "1. 只重排 Hybrid top-10，因此 Recall@10 不变，nDCG/MRR 变化；\n"
        "2. 只跑前 40 条 test 查询，样本小，结论仅作方向性参考；\n"
        "3. listwise LLM rerank 成本高，本 demo 没有在 train 上做 prompt 调优；\n"
        "4. 结果缓存到 workspace/，避免重复调用；\n"
        "5. 生产可用 cross-encoder 更便宜，或 LLM 只重排 top-20。"
    )


if __name__ == "__main__":
    main()
