"""Demo 02：向量检索 —— embedding + 余弦相似度

和 Demo 01 使用同一套分块，对比两种检索：
- BM25：关键词精确匹配，可解释，无需训练
- 向量检索：语义相似，能处理同义改写

Embedding 模型：qwen3-embedding:0.6b（由 ModelScope 的 GGUF 导入 Ollama）。
首次运行会计算 57 个分块的向量并缓存到 index/，之后直接加载。

运行：
    uv run python 02_dense_search.py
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

SYSTEM_PROMPT = (
    "你是一个严谨的文档问答助手。"
    "只根据提供的资料回答问题；资料不足时直接回答「资料中没有提到」，不要编造。"
    "回答末尾用编号列出引用的资料，例如 [1][3]。 /no_think"
)


def answer_with_retrieval(
    question: str, results: list[tuple[float, int]], chunks: list[dict]
) -> None:
    context_blocks = []
    for rank, (_, idx) in enumerate(results, 1):
        chunk = chunks[idx]
        context_blocks.append(
            f"[{rank}] 来源：{chunk['source']}（{chunk['heading']}）\n{chunk['text']}"
        )

    user_prompt = (
        "资料：\n\n"
        + "\n\n".join(context_blocks)
        + f"\n\n问题：{question}\n\n"
        "请只根据以上资料回答，并在末尾列出引用编号。"
    )

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    print("回答：")
    print(response.choices[0].message.content)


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

    print("\n" + "=" * 70)
    print("检索评测（章节级 hit@k，16 条标注查询）")
    print("=" * 70)
    for name, search_fn in [("BM25", bm25_search), ("Dense", dense)]:
        hit1, hit4, mrr = evaluate_search(search_fn, chunks, eval_set)
        print(f"  {name:5s}  hit@1={hit1:.1%}  hit@4={hit4:.1%}  MRR={mrr:.3f}")

    question = "混合检索里的 RRF 怎么计算？"
    print("\n" + "=" * 70)
    print(f"同一个问题的 Top-{TOP_K}：{question}")
    print("=" * 70)
    for name, search_fn in [("BM25", bm25_search), ("Dense", dense)]:
        print(f"\n[{name}]")
        for rank, (score, idx) in enumerate(search_fn(question, TOP_K), 1):
            chunk = chunks[idx]
            print(
                f"  {rank}. {score:6.3f}  {chunk['source']}  «{chunk['heading']}»"
            )

    question = "给 Agent 文件权限时应该做哪些安全措施？"
    print("\n" + "=" * 70)
    print(f"用向量检索结果生成回答：{question}")
    print("=" * 70)
    answer_with_retrieval(question, dense(question, TOP_K), chunks)


if __name__ == "__main__":
    main()
