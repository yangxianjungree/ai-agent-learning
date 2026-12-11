"""Demo 05：Agentic RAG —— 把检索变成 agent 的工具

固定流程的 RAG：一次检索 → 一次生成。
Agentic RAG：把 search_docs 交给模型，由它决定搜什么、搜几次、
是否需要换关键词再搜——检索策略本身也交给模型。

运行：
    uv run python 05_rag_agent.py
"""

import json
import os

from dotenv import load_dotenv
from openai import OpenAI

from rag_common import BM25, load_chunks, tokenize

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("LLM_API_KEY", "ollama"),
)
MODEL = os.getenv("LLM_MODEL", "qwen3:8b")

MAX_ITERATIONS = 8

SYSTEM_PROMPT = (
    "你是一个会检索资料的助手，用中文回答。"
    "遇到需要事实依据的问题，先调用 search_docs 检索；可以多次检索、换不同关键词。"
    "回答只能依据检索到的资料，资料不足时说明缺少什么。"
    "引用时使用检索结果里的编号和来源文件名。"
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "在本地知识库中检索与该查询最相关的文档片段。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "检索关键词或问题，可以换不同表述多次检索",
                    },
                    "k": {
                        "type": "integer",
                        "description": "返回片段数，默认 4，最大 8",
                    },
                },
                "required": ["query"],
            },
        },
    }
]

chunks = load_chunks()
bm25 = BM25([tokenize(c["text"]) + tokenize(c["heading"]) for c in chunks])

# 给每次检索结果一个全局编号，方便模型在答案里引用
_result_counter = 0


def search_docs(query: str, k: int = 4) -> str:
    global _result_counter
    k = max(1, min(int(k), 8))
    results = bm25.top_k(query, k)
    blocks = []
    for _, idx in results:
        _result_counter += 1
        chunk = chunks[idx]
        blocks.append(
            f"[R{_result_counter}] 来源：{chunk['source']}（{chunk['heading']}）\n"
            f"{chunk['text']}"
        )
    return "\n\n".join(blocks) if blocks else "（没有检索到相关内容）"


TOOL_IMPLEMENTATIONS = {"search_docs": search_docs}


def execute_tool(name: str, arguments_json: str) -> str:
    func = TOOL_IMPLEMENTATIONS.get(name)
    if func is None:
        return f"错误：未知工具 {name!r}"
    try:
        args = json.loads(arguments_json) if arguments_json else {}
    except json.JSONDecodeError as e:
        return f"错误：参数不是合法 JSON：{e}"
    try:
        return func(**args)
    except TypeError as e:
        return f"错误：工具参数不匹配：{e}"


def run(question: str) -> None:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    print("=" * 70)
    print("用户：", question)
    print("=" * 70)

    for step in range(1, MAX_ITERATIONS + 1):
        print(f"\n--- 第 {step} 轮 ---")

        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
        )
        msg = response.choices[0].message

        if not msg.tool_calls:
            print("    模型不再调用工具 → 结束")
            print("\n[最终回答]")
            print(msg.content)
            return

        messages.append(msg)

        for call in msg.tool_calls:
            name = call.function.name
            args_json = call.function.arguments
            print(f"    检索：{name}({args_json})")
            result = execute_tool(name, args_json)
            preview = result if len(result) <= 160 else result[:160] + "…"
            print(f"    → {preview}")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": result,
                }
            )

    print(f"\n⚠️ 达到最大轮数 {MAX_ITERATIONS}，强制停止。")


if __name__ == "__main__":
    run(
        "给 Agent 文件权限时应该做哪些安全措施？"
        "这些思路和 MCP 的权限控制有什么相通之处？"
    )
