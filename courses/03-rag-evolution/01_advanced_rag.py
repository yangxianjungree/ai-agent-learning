"""Lesson 01：Advanced RAG —— 查询变换（Multi-Query / HyDE）

基础 RAG 直接把用户原话拿去检索；Advanced RAG 先改造查询：

- Multi-Query：让模型生成多个同义、不同角度的查询，分别检索后用 RRF 融合
- HyDE：让模型先写一段「假设答案」，用这段答案的向量去检索
  （答案和资料在表达上更接近，缓解「问题与文档用词不一致」）

本课复用 Course 02 的语料和 gold 标注评测集，量化这些技巧是否真的有效。
为控制运行时间，评测取 8 条查询；生成的查询变体会缓存在 index/ 下。

运行：
    uv run python 01_advanced_rag.py
"""

import json
import os
import re

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

from dense_retrieval import INDEX_DIR, build_or_load_index, dense_search, embed_texts
from rag_common import BM25, evaluate_search, load_chunks, load_eval, tokenize

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("LLM_API_KEY", "ollama"),
)
MODEL = os.getenv("LLM_MODEL", "qwen3:8b")

TOP_K = 6
CANDIDATES = 10
RRF_K = 60
VARIANTS_PATH = INDEX_DIR / "advanced_rag_variants.json"

SYSTEM = "你是一个简洁的中文助手。 /no_think"


# ---------- 查询变换 ----------
def llm_text(prompt: str, temperature: float = 0.7) -> str:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
    )
    return (response.choices[0].message.content or "").strip()


def generate_multi_query(query: str) -> list[str]:
    prompt = (
        "请为下面的检索问题生成 3 个意思相同但表述不同的查询。\n"
        "每行只写一个查询，不要编号、不要解释。\n\n"
        f"问题：{query}"
    )
    text = llm_text(prompt)
    variants: list[str] = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.、)])\s*", "", line).strip()
        if line and line != query and line not in variants:
            variants.append(line)
    return variants[:3]


def generate_hyde(query: str) -> str:
    prompt = (
        "请写一段约 100 字的中文资料段落，内容要能回答下面的问题。\n"
        "直接写段落，不要提到问题或假设，不要分点。\n\n"
        f"问题：{query}"
    )
    return llm_text(prompt, temperature=0.3)


def build_or_load_variants(queries: list[str]) -> dict:
    INDEX_DIR.mkdir(exist_ok=True)
    cache: dict = {}
    if VARIANTS_PATH.exists():
        cache = json.loads(VARIANTS_PATH.read_text(encoding="utf-8"))

    missing = [q for q in queries if q not in cache]
    if missing:
        print(f"生成查询变换：{len(missing)} 条查询（每条 2 次模型调用）...")

    for query in missing:
        print(f"  - {query}")
        variants = generate_multi_query(query)
        hyde = generate_hyde(query)
        cache[query] = {"variants": variants, "hyde": hyde}
        VARIANTS_PATH.write_text(
            json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    return cache


# ---------- 检索工具 ----------
def rrf_fuse(
    rankings: list[list[tuple[float, int]]],
    top_n: int,
    rrf_k: int = RRF_K,
) -> list[tuple[float, int]]:
    scores: dict[int, float] = {}
    for ranked in rankings:
        for rank, (_, idx) in enumerate(ranked, 1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [(score, idx) for idx, score in ordered[:top_n]]


def dense_search_with_text(
    text: str, vectors: np.ndarray, k: int
) -> list[tuple[float, int]]:
    """HyDE 用：把一段「假设答案」当作文档来编码，不加查询指令。"""
    vector = embed_texts([text])[0]
    scores = vectors @ vector
    order = np.argsort(-scores)[:k]
    return [(float(scores[i]), int(i)) for i in order]


# ---------- 主流程 ----------
def main() -> None:
    chunks = load_chunks()
    vectors = build_or_load_index(chunks)
    bm25 = BM25(
        [tokenize(c["text"]) + tokenize(c["heading"]) for c in chunks]
    )

    # 8 条查询，覆盖不同主题；评测集完整版在 Course 02
    eval_set = load_eval()[::2]
    variants_cache = build_or_load_variants([item["query"] for item in eval_set])

    def bm25_base(query: str, k: int) -> list[tuple[float, int]]:
        return bm25.top_k(query, k)

    def dense_base(query: str, k: int) -> list[tuple[float, int]]:
        return dense_search(query, vectors, k)

    def mq_bm25(query: str, k: int) -> list[tuple[float, int]]:
        queries = [query] + variants_cache[query]["variants"]
        return rrf_fuse([bm25.top_k(q, CANDIDATES) for q in queries], k)

    def mq_dense(query: str, k: int) -> list[tuple[float, int]]:
        queries = [query] + variants_cache[query]["variants"]
        return rrf_fuse(
            [dense_search(q, vectors, CANDIDATES) for q in queries], k
        )

    def hyde_dense(query: str, k: int) -> list[tuple[float, int]]:
        hyde = variants_cache[query]["hyde"]
        if not hyde:
            return dense_base(query, k)
        return dense_search_with_text(hyde, vectors, k)

    def mq_hyde(query: str, k: int) -> list[tuple[float, int]]:
        queries = [query] + variants_cache[query]["variants"]
        rankings = [
            dense_search(q, vectors, CANDIDATES) for q in queries
        ]
        if variants_cache[query]["hyde"]:
            rankings.append(
                dense_search_with_text(
                    variants_cache[query]["hyde"], vectors, CANDIDATES
                )
            )
        return rrf_fuse(rankings, k)

    methods = [
        ("BM25 baseline", bm25_base),
        ("Dense baseline", dense_base),
        ("Multi-Query (BM25)", mq_bm25),
        ("Multi-Query (Dense)", mq_dense),
        ("HyDE (Dense)", hyde_dense),
        ("Multi-Query + HyDE", mq_hyde),
    ]

    print("\n" + "=" * 72)
    print("Advanced RAG 查询变换评测（8 条查询，章节级 hit@k）")
    print("=" * 72)
    results = []
    for name, search_fn in methods:
        hit1, hit4, mrr = evaluate_search(search_fn, chunks, eval_set)
        results.append((name, hit1, hit4, mrr))
        print(f"  {name:<22} hit@1={hit1:.1%}  hit@4={hit4:.1%}  MRR={mrr:.3f}")

    question = "混合检索里的 RRF 怎么计算？"
    info = variants_cache[question]

    print("\n" + "=" * 72)
    print("案例：", question)
    print("=" * 72)
    print("Multi-Query 生成的变体：")
    for variant in info["variants"]:
        print("  -", variant)
    print("HyDE 假设段落：")
    print("  " + info["hyde"][:160] + ("…" if len(info["hyde"]) > 160 else ""))

    show = [
        ("BM25 baseline", bm25_base),
        ("Dense baseline", dense_base),
        ("Multi-Query (Dense)", mq_dense),
        ("HyDE (Dense)", hyde_dense),
    ]
    for name, search_fn in show:
        print(f"\n[{name}] Top-{TOP_K}")
        for rank, (score, idx) in enumerate(search_fn(question, TOP_K), 1):
            chunk = chunks[idx]
            print(
                f"  {rank}. {score:7.4f}  {chunk['source']}  «{chunk['heading']}»"
            )

    best = max(results, key=lambda row: row[3])
    print(f"\n本次最佳：{best[0]}（MRR={best[3]:.3f}）")
    if best[0] == "Dense baseline":
        print(
            "查询变换没有超过 Dense baseline——它们不是无条件优化，"
            "而且会增加模型调用与延迟。"
        )
    else:
        print("查询变换带来了提升，但仍要检查额外延迟与成本是否值得。")
    print(
        "注意：HyDE 生成的假设段落可能包含错误（本次就把 RRF 公式写错了），"
        "它只用于检索向量，不会直接作为答案。"
    )


if __name__ == "__main__":
    main()
