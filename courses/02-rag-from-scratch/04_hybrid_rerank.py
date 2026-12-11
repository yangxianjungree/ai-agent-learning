"""Demo 04：混合检索 + RRF + LLM 重排

- BM25 擅长精确匹配，向量检索擅长语义相似
- RRF（倒数排名融合）直接融合两路排名，不需要对齐分数量纲：
      score(doc) = Σ 1 / (k + rank_i(doc))
- 可选：用 LLM 对融合后的候选做 listwise 重排

运行：
    uv run python 04_hybrid_rerank.py
"""

import os

from dotenv import load_dotenv
from openai import OpenAI

from dense_retrieval import build_or_load_index, dense_search
from rag_common import BM25, evaluate_search, load_chunks, load_eval, tokenize

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("LLM_API_KEY", "ollama"),
)
MODEL = os.getenv("LLM_MODEL", "qwen3:8b")

TOP_K = 6
RRF_CANDIDATES = 20
RRF_K = 60
# 权重来自本评测集上的小规模扫描：BM25:Dense = 2:1 最好。
# 换语料要重新扫描；这也说明混合检索不是「自动更优」。
BM25_WEIGHT = 2.0
DENSE_WEIGHT = 1.0


def rrf_fuse(
    rankings: list[list[tuple[float, int]]],
    top_n: int,
    rrf_k: int = RRF_K,
    weights: tuple[float, ...] = (1.0, 1.0),
) -> list[tuple[float, int]]:
    """加权倒数排名融合：只使用排名，不使用原始分数。"""
    scores: dict[int, float] = {}
    for ranked, weight in zip(rankings, weights):
        for rank, (_, idx) in enumerate(ranked, 1):
            scores[idx] = scores.get(idx, 0.0) + weight / (rrf_k + rank)
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [(score, idx) for idx, score in ordered[:top_n]]


def llm_rerank(
    query: str,
    candidates: list[tuple[float, int]],
    chunks: list[dict],
    keep: int = TOP_K,
) -> tuple[list[tuple[float, int]], str]:
    """让模型对候选片段做相关性排序；解析失败时回退原始顺序。"""
    lines = []
    for i, (_, idx) in enumerate(candidates, 1):
        text = chunks[idx]["text"].replace("\n", " ")[:180]
        lines.append(f"{i}. {text}")

    prompt = (
        f"问题：{query}\n\n候选片段：\n"
        + "\n".join(lines)
        + f"\n\n请按相关性从高到低选出最相关的 {keep} 个片段编号，"
        "只输出编号，用逗号分隔，不要解释。 /no_think"
    )

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "你是一个检索结果重排器，只输出编号。"},
            {"role": "user", "content": prompt},
        ],
    )
    raw = response.choices[0].message.content or ""

    picked: list[tuple[float, int]] = []
    for token in raw.replace("，", ",").split(","):
        token = token.strip()
        if not token.isdigit():
            continue
        index = int(token) - 1
        if 0 <= index < len(candidates) and candidates[index] not in picked:
            picked.append(candidates[index])

    if not picked:
        return candidates[:keep], raw
    return picked[:keep], raw


def print_results(title: str, results: list[tuple[float, int]], chunks: list[dict]) -> None:
    print(f"\n[{title}]")
    for rank, (score, idx) in enumerate(results, 1):
        chunk = chunks[idx]
        print(
            f"  {rank}. {score:7.4f}  {chunk['source']}  «{chunk['heading']}»"
        )


def main() -> None:
    chunks = load_chunks()
    vectors = build_or_load_index(chunks)
    eval_set = load_eval()

    bm25 = BM25(
        [tokenize(c["text"]) + tokenize(c["heading"]) for c in chunks]
    )

    def bm25_search(query: str, k: int) -> list[tuple[float, int]]:
        return bm25.top_k(query, k)

    def dense(query: str, k: int) -> list[tuple[float, int]]:
        return dense_search(query, vectors, k)

    def hybrid(query: str, k: int) -> list[tuple[float, int]]:
        return rrf_fuse(
            [
                bm25_search(query, RRF_CANDIDATES),
                dense(query, RRF_CANDIDATES),
            ],
            k,
            weights=(BM25_WEIGHT, DENSE_WEIGHT),
        )

    print("=" * 70)
    print("检索评测（章节级，16 条查询）")
    print("=" * 70)
    for name, search_fn in [
        ("BM25", bm25_search),
        ("Dense", dense),
        ("Hybrid", hybrid),
    ]:
        hit1, hit4, mrr = evaluate_search(search_fn, chunks, eval_set)
        print(f"  {name:6s}  hit@1={hit1:.1%}  hit@4={hit4:.1%}  MRR={mrr:.3f}")
    print(
        "  说明：本评测集上 Hybrid 与单独的 Dense 接近；"
        "混合检索不是自动更优，需要按语料调权重并用评测集验证。"
    )

    question = "混合检索里的 RRF 怎么计算？"
    print("\n" + "=" * 70)
    print(f"同一个问题的 Top-{TOP_K}：{question}")
    print("=" * 70)
    print_results("BM25", bm25_search(question, TOP_K), chunks)
    print_results("Dense", dense(question, TOP_K), chunks)
    print_results("Hybrid (RRF)", hybrid(question, TOP_K), chunks)

    print("\n" + "=" * 70)
    print("LLM 重排（在 Hybrid 的 Top-12 候选上）")
    print("=" * 70)
    candidates = hybrid(question, 12)
    reranked, raw = llm_rerank(question, candidates, chunks)
    print("模型输出：", raw.strip()[:120])
    print_results("Hybrid + LLM rerank", reranked, chunks)


if __name__ == "__main__":
    main()
