"""Lesson 08：SAG2-lite —— 无嵌入多跳检索分支

SAG2 原论文（arXiv:2610.22588）的核心是：
- 只用 SQLite FTS5 + BM25 建词法索引（不建 embedding）
- 查询时用一个决策模型 JEV 判断每个候选段落是否是答案链上的必要证据
- 高分段落提供新词项，再走一轮 BM25（passage → term → passage）

JEV 是闭源的托管决策模型，本课用本地 qwen3:8b 做近似：
一次给模型 6 个候选段落，让它输出 0-100 的证据分。
这不是复现 SOTA，而是把「词法召回 + 证据重排 + 词项扩展」的机制跑通。

运行：
    uv run python 08_sag2_lite.py
"""

import json
import os
import re
from collections import Counter

from dotenv import load_dotenv
from openai import OpenAI

from dense_retrieval import build_or_load_index, dense_search
from rag_common import BM25, load_chunks, tokenize

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("LLM_API_KEY", "ollama"),
)
MODEL = os.getenv("LLM_MODEL", "qwen3:8b")

TOP_K = 6
CANDIDATES = 8
RRF_K = 60

SYSTEM = "你是一个证据判断器，只输出 JSON。 /no_think"

MULTIHOP = [
    {
        "query": "BM25 和向量检索各自擅长什么？混合检索如何结合它们？",
        "sources": ["06-embeddings.md", "07-bm25.md", "09-hybrid-search.md"],
    },
    {
        "query": "给 Agent 文件权限的安全措施，和 MCP 的权限控制有什么相通之处？",
        "sources": ["12-mcp.md", "14-safety.md"],
    },
    {
        "query": "模型调用工具的过程是怎样的？MCP 与这个过程是什么关系？",
        "sources": ["02-tool-calling.md", "12-mcp.md"],
    },
    {
        "query": "上下文太长会有什么问题？上下文管理和 RAG 分别怎么应对？",
        "sources": ["03-context-management.md", "04-rag-intro.md"],
    },
    {
        "query": "混合检索里的 RRF 怎么计算？它和 BM25、向量检索是什么关系？",
        "sources": ["06-embeddings.md", "07-bm25.md", "09-hybrid-search.md"],
    },
]

STOPWORDS = {
    "我们",
    "可以",
    "需要",
    "进行",
    "使用",
    "一个",
    "这个",
    "以及",
    "问题",
    "方法",
    "内容",
    "时候",
    "如果",
    "因为",
    "所以",
    "如何",
    "什么",
    "哪些",
    "之间",
    "不是",
}


def rrf_fuse(
    rankings: list[list[tuple[float, int]]],
    top_n: int,
) -> list[tuple[float, int]]:
    scores: dict[int, float] = {}
    for ranked in rankings:
        for rank, (_, idx) in enumerate(ranked, 1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (RRF_K + rank)
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [(score, idx) for idx, score in ordered[:top_n]]


def llm_evidence_scores(question: str, candidates: list[dict]) -> list[float]:
    """用本地模型近似 JEV：判断每段是否是答案链上的必要证据。"""
    lines = []
    for index, chunk in enumerate(candidates, 1):
        snippet = chunk["text"].replace("\n", " ")[:300]
        lines.append(
            f"[{index}] 来源：{chunk['source']}（{chunk['heading']}）\n{snippet}"
        )

    prompt = (
        f"问题：{question}\n\n候选段落：\n"
        + "\n\n".join(lines)
        + "\n\n请判断每个段落是否是回答该问题所必需的证据，给出 0-100 的分数。"
        "只输出 JSON 数组，例如 "
        '[{"id":1,"score":80},{"id":2,"score":20}]，不要解释。'
    )
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
    )
    text = response.choices[0].message.content or ""
    scores = [50.0] * len(candidates)
    match = re.search(r"\[.*\]", text, re.S)
    if match:
        try:
            data = json.loads(match.group(0))
            for item in data:
                if not isinstance(item, dict):
                    continue
                index = int(item.get("id", 0)) - 1
                if 0 <= index < len(candidates):
                    scores[index] = float(item.get("score", 50))
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
    return scores


def expand_terms(
    query: str,
    passages: list[dict],
    limit: int = 5,
) -> list[str]:
    query_tokens = set(tokenize(query))
    counts: Counter[str] = Counter()
    for passage in passages:
        for token in tokenize(passage["text"]):
            if len(token) < 2 or token in query_tokens or token in STOPWORDS:
                continue
            counts[token] += 1
    return [token for token, _ in counts.most_common(limit)]


def sag2_lite(
    query: str,
    bm25: BM25,
    chunks: list[dict],
) -> tuple[list[tuple[float, int]], list[str], list[float], list[tuple[float, int]]]:
    round1 = bm25.top_k(query, CANDIDATES)
    candidates = [chunks[idx] for _, idx in round1]
    scores = llm_evidence_scores(query, candidates)

    order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)
    top_passages = [candidates[i] for i in order[:3]]
    terms = expand_terms(query, top_passages)

    expansion_query = query + " " + " ".join(terms)
    round2 = bm25.top_k(expansion_query, CANDIDATES)
    fused = rrf_fuse([round1, round2], TOP_K)
    return fused, terms, scores, round1


def coverage(ranked: list[tuple[float, int]], chunks: list[dict], sources: list[str]) -> float:
    got = {chunks[idx]["source"] for _, idx in ranked[:TOP_K]}
    return len(got & set(sources)) / len(set(sources))


def main() -> None:
    chunks = load_chunks()
    vectors = build_or_load_index(chunks)
    bm25 = BM25(
        [tokenize(c["text"]) + tokenize(c["heading"]) for c in chunks]
    )

    def bm25_search(query: str, k: int) -> list[tuple[float, int]]:
        return bm25.top_k(query, k)

    def dense(query: str, k: int) -> list[tuple[float, int]]:
        return dense_search(query, vectors, k)

    def hybrid(query: str, k: int) -> list[tuple[float, int]]:
        return rrf_fuse(
            [bm25.top_k(query, 10), dense_search(query, vectors, 10)], k
        )

    methods = [
        ("BM25", bm25_search),
        ("Dense", dense),
        ("Hybrid", hybrid),
    ]

    print("=" * 78)
    print("SAG2-lite：无嵌入多跳检索分支（用本地 qwen3 近似 JEV）")
    print("=" * 78)
    print("\nSAG2-lite 处理每条查询：BM25 召回 → LLM 证据打分 → 词项扩展 → 再召回")

    sag2_results = {}
    for item in MULTIHOP:
        fused, terms, scores, _ = sag2_lite(item["query"], bm25, chunks)
        sag2_results[item["query"]] = (fused, terms, scores)

    print("\n多跳覆盖率（Top-6 覆盖所需来源）：")
    print(f"{'方法':<12} {'平均覆盖率':>10} {'全覆盖率':>10}")
    print("-" * 40)

    for name, search_fn in methods:
        coverages = [
            coverage(search_fn(item["query"], TOP_K), chunks, item["sources"])
            for item in MULTIHOP
        ]
        all_rate = sum(c == 1.0 for c in coverages) / len(coverages)
        print(
            f"{name:<12} {sum(coverages)/len(coverages):>9.1%} "
            f"{all_rate:>9.1%}"
        )

    sag2_coverages = [
        coverage(sag2_results[item["query"]][0], chunks, item["sources"])
        for item in MULTIHOP
    ]
    sag2_all = sum(c == 1.0 for c in sag2_coverages) / len(sag2_coverages)
    print(
        f"{'SAG2-lite':<12} {sum(sag2_coverages)/len(sag2_coverages):>9.1%} "
        f"{sag2_all:>9.1%}"
    )

    question = MULTIHOP[0]["query"]
    fused, terms, scores = sag2_results[question]
    print("\n" + "=" * 78)
    print("案例：", question)
    print("=" * 78)
    print("第一轮 BM25 候选（LLM 证据分）：")
    round1 = bm25.top_k(question, CANDIDATES)
    for rank, (_, idx) in enumerate(round1, 1):
        chunk = chunks[idx]
        print(
            f"  [{rank}] score={scores[rank-1]:5.1f}  "
            f"{chunk['source']} «{chunk['heading']}»"
        )
    print("\n扩展词项：", terms)
    print("SAG2-lite 最终 Top-6：")
    for rank, (score, idx) in enumerate(fused, 1):
        chunk = chunks[idx]
        print(f"  {rank}. {score:.4f}  {chunk['source']} «{chunk['heading']}»")

    print("\n说明：")
    print("1. 原版 SAG2 用 SQLite FTS5 + JEV 决策模型；本课用项目 BM25 + 本地 qwen3 近似；")
    print("2. JEV 不生成文本，只输出证据判断；本课的 qwen3 评分也是同一种角色；")
    print("3. 本课只做一轮证据评分 + 一轮词项扩展，原论文最多两轮；")
    print("4. 这条分支的意义：embedding 不是多跳检索的唯一路线，"
          "词法召回 + 查询时证据判断也可以很强。")


if __name__ == "__main__":
    main()
