"""Lesson 01：代码 RAG —— 按符号切分，而不是按字符硬切

代码检索的难点：
- 一个函数/类跨多行，固定窗口会切断签名和实现；
- 变量名、函数名、参数默认值都是强检索信号；
- 回答需要精确到符号，而不是“某个文件”。

本课用 Python `ast` 抽取函数/方法作为 chunk：
1. 固定窗口 BM25（baseline）
2. AST 符号 BM25
3. AST 符号 Dense
4. AST 符号 Hybrid（RRF）

评测 6 条代码问题：hit@1 / hit@4 / MRR + 答案关键词。

运行：
    uv run python 01_code_rag.py
"""

import numpy as np

from dense_retrieval import QUERY_INSTRUCTION, build_or_load_index, embed_texts
from domain_utils import (
    CODEBASE_DIR,
    chat,
    code_tokens,
    load_code_symbols,
    symbol_text,
)
from rag_common import BM25, chunk_document

TOP_K = 4
RRF_K = 60

QUESTIONS = [
    {
        "query": "rrf_fuse 的 k 参数默认值是多少？",
        "symbol": "rrf_fuse",
        "keywords": ["60"],
    },
    {
        "query": "BM25 的 k1 和 b 默认值是什么？",
        "symbol": "BM25.__init__",
        "keywords": ["1.5", "0.75"],
    },
    {
        "query": "chunk_text 的 overlap 默认值是多少？",
        "symbol": "chunk_text",
        "keywords": ["80"],
    },
    {
        "query": "Retriever.search 默认返回几个结果？",
        "symbol": "Retriever.search",
        "keywords": ["5"],
    },
    {
        "query": "split_sentences 用什么分隔句子？",
        "symbol": "split_sentences",
        "keywords": ["标点", "换行"],
    },
    {
        "query": "BM25.top_k 返回什么？",
        "symbol": "BM25.top_k",
        "keywords": ["前", "排序"],
    },
]


def bm25_top_k_tokens(
    bm25: BM25, tokens: list[str], k: int
) -> list[tuple[float, int]]:
    """rag_common.BM25.top_k 接收字符串；这里直接用已分好的代码 token。"""
    scored = [
        (bm25.score(tokens, index), index) for index in range(bm25.n_docs)
    ]
    scored.sort(reverse=True)
    return scored[:k]


def rrf_fuse(rankings: list[list[tuple[float, int]]]) -> list[tuple[float, int]]:
    scores: dict[int, float] = {}
    for ranked in rankings:
        for rank, (_, index) in enumerate(ranked, 1):
            scores[index] = scores.get(index, 0.0) + 1.0 / (RRF_K + rank)
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [(score, index) for index, score in ordered]


def fixed_window_chunks() -> list[dict]:
    chunks = []
    for path in sorted(CODEBASE_DIR.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        for chunk in chunk_document(
            str(path.relative_to(CODEBASE_DIR)),
            source,
            size=300,
            overlap=50,
        ):
            chunks.append(chunk)
    return chunks


def rank_of_symbol(
    ranked: list[tuple[float, int]], docs: list[dict], expected: str
) -> int | None:
    for rank, (_, index) in enumerate(ranked, 1):
        doc = docs[index]
        if doc.get("symbol") == expected:
            return rank
        if expected in doc.get("text", ""):
            return rank
    return None


def evaluate(
    name: str, search_fn, docs: list[dict]
) -> tuple[float, float, float]:
    hit1 = hit4 = 0
    mrr = 0.0
    for item in QUESTIONS:
        ranked = search_fn(item["query"], len(docs))
        rank = rank_of_symbol(ranked, docs, item["symbol"])
        if rank:
            hit1 += rank == 1
            hit4 += rank <= 4
            mrr += 1.0 / rank
    n = len(QUESTIONS)
    return hit1 / n, hit4 / n, mrr / n


def main() -> None:
    symbols = load_code_symbols()
    print(f"AST 符号：{len(symbols)} 个")
    for symbol in symbols:
        print(
            f"  {symbol['symbol']:<24} "
            f"{symbol['source']}:{symbol['lineno']}  {symbol['signature']}"
        )

    fixed_chunks = fixed_window_chunks()
    print(f"固定窗口块：{len(fixed_chunks)} 个")

    symbol_bm25 = BM25(
        [code_tokens(symbol_text(symbol)) for symbol in symbols]
    )
    fixed_bm25 = BM25([code_tokens(chunk["text"]) for chunk in fixed_chunks])
    symbol_vectors = build_or_load_index(symbols)

    query_vectors = {
        item["query"]: embed_texts([QUERY_INSTRUCTION + item["query"]])[0]
        for item in QUESTIONS
    }

    def fixed_search(query: str, k: int):
        return bm25_top_k_tokens(fixed_bm25, code_tokens(query), k)

    def symbol_bm25_search(query: str, k: int):
        return bm25_top_k_tokens(symbol_bm25, code_tokens(query), k)

    def symbol_dense_search(query: str, k: int):
        scores = symbol_vectors @ query_vectors[query]
        order = np.argsort(-scores)[:k]
        return [(float(scores[index]), int(index)) for index in order]

    def symbol_hybrid_search(query: str, k: int):
        return rrf_fuse(
            [
                bm25_top_k_tokens(symbol_bm25, code_tokens(query), k * 2),
                symbol_dense_search(query, k * 2),
            ]
        )[:k]

    configs = [
        ("固定窗口 BM25", fixed_search, fixed_chunks),
        ("AST BM25", symbol_bm25_search, symbols),
        ("AST Dense", symbol_dense_search, symbols),
        ("AST Hybrid", symbol_hybrid_search, symbols),
    ]

    print("\n" + "=" * 78)
    print("代码检索（6 条问题）")
    print("=" * 78)
    print(f"{'方案':<16} {'hit@1':>7} {'hit@4':>7} {'MRR':>7}")
    print("-" * 40)
    results = []
    for name, search_fn, docs in configs:
        metrics = evaluate(name, search_fn, docs)
        results.append((name, metrics))
        print(
            f"{name:<16} {metrics[0]:>6.0%} {metrics[1]:>6.0%} "
            f"{metrics[2]:>7.3f}"
        )

    print("\n" + "=" * 78)
    print("答案生成（Hybrid top-3）")
    print("=" * 78)

    correct = 0
    for item in QUESTIONS[:3]:
        ranked = symbol_hybrid_search(item["query"], 3)
        context = "\n\n".join(
            f"[{rank}] {symbols[index]['symbol']} "
            f"({symbols[index]['source']}:{symbols[index]['lineno']})\n"
            f"{symbols[index]['text']}"
            for rank, (_, index) in enumerate(ranked, 1)
        )
        answer = chat(
            [
                {
                    "role": "system",
                    "content": "你是代码问答助手，只根据代码回答。 /no_think",
                },
                {
                    "role": "user",
                    "content": (
                        f"代码：\n{context}\n\n问题：{item['query']}\n"
                        "请给出答案和对应的符号名。"
                    ),
                },
            ],
            temperature=0.0,
            max_tokens=250,
        )
        normalized = answer.replace(" ", "")
        coverage = sum(
            keyword.replace(" ", "") in normalized
            for keyword in item["keywords"]
        ) / len(item["keywords"])
        correct += coverage >= 0.5
        print(f"\n问题：{item['query']}")
        print(f"  期望符号：{item['symbol']}")
        print(f"  答案：{answer[:220]}")
        print(f"  关键词覆盖：{coverage:.0%}")

    print(
        "\n说明：\n"
        "1. AST 按函数/方法切分，保留签名、默认值和实现边界；\n"
        "2. 固定窗口会切断函数，可能把多个符号混进一个块；\n"
        "3. 代码检索要同时索引标识符整体和 snake_case 片段；\n"
        "4. 真实代码库还要处理跨文件引用、类型信息、调用图和增量更新。"
    )


if __name__ == "__main__":
    main()
