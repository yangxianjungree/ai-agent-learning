"""Demo 01：最小的 RAG 闭环 —— 手写 BM25 检索

流程：
  加载 data/*.md → 按标题/句子分块 → 建 BM25 索引 → 检索 Top-K
  → 把分块拼进提示词 → 模型基于资料回答并引用

分块、tokenizer、BM25 的实现都在 rag_common.py，后续 demo 直接复用。

运行：
    uv run python 01_naive_rag_bm25.py
    uv run python 01_naive_rag_bm25.py "BM25 里的 IDF 是什么意思？"
"""

import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

from rag_common import BM25, load_chunks, tokenize

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("LLM_API_KEY", "ollama"),
)
MODEL = os.getenv("LLM_MODEL", "qwen3:8b")

# Top-K 太小会漏掉相关分块，太大会稀释上下文；先用 6，Demo 03 用评测集选参数
TOP_K = 6

SYSTEM_PROMPT = (
    "你是一个严谨的文档问答助手。"
    "只根据提供的资料回答问题；资料不足时直接回答「资料中没有提到」，不要编造。"
    "回答末尾用编号列出引用的资料，例如 [1][3]。 /no_think"
)


def answer(question: str, index: BM25, chunks: list[dict]) -> None:
    results = index.top_k(question, TOP_K)

    print("\n" + "=" * 70)
    print("问题：", question)
    print("-" * 70)
    print("检索结果：")
    for rank, (score, idx) in enumerate(results, 1):
        chunk = chunks[idx]
        print(f"  [{rank}] score={score:5.2f}  {chunk['source']}  «{chunk['heading']}»")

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
    print("-" * 70)
    print("回答：")
    print(response.choices[0].message.content)


def main() -> None:
    chunks = load_chunks()
    sources = {c["source"] for c in chunks}
    # 章节标题额外加权：heading 在分块正文里已出现一次，这里再加一次
    index = BM25(
        [tokenize(c["text"]) + tokenize(c["heading"]) for c in chunks]
    )
    print(f"已加载 {len(sources)} 篇文档，切成 {len(chunks)} 个分块")

    if len(sys.argv) > 1:
        questions = [" ".join(sys.argv[1:])]
    else:
        questions = [
            "RAG 的典型流程包含哪些步骤？",
            "混合检索里的 RRF 怎么计算？",
            "给 Agent 文件权限时应该做哪些安全措施？",
        ]

    for question in questions:
        answer(question, index, chunks)


if __name__ == "__main__":
    main()
