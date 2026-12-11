"""Lesson 05：Agentic RAG —— 模型自主选择检索工具

前几课的检索流程由代码固定；Agentic RAG 把检索本身交给模型：

- search_docs：混合检索（BM25 + 向量），拿原文证据
- query_relations：查询本体图谱里的类型化关系，拿结构化证据

模型自己决定搜什么、用哪个工具、搜几次。依赖 Lesson 03 生成的本体三元组；
如果还没生成，query_relations 会提示先运行 03_ontology_rag.py。

运行：
    uv run python 05_agentic_rag.py
"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from dense_retrieval import INDEX_DIR, build_or_load_index, dense_search
from rag_common import BM25, load_chunks, tokenize

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("LLM_API_KEY", "ollama"),
)
MODEL = os.getenv("LLM_MODEL", "qwen3:8b")

MAX_ITERATIONS = 8
TOP_CANDIDATES = 10
RRF_K = 60
ONTOLOGY_PATH = INDEX_DIR / "ontology_triples.json"

SYSTEM_PROMPT = (
    "你是一个会检索的助手，用中文回答。"
    "需要原文事实时调用 search_docs；需要实体之间的关系时调用 query_relations。"
    "可以多次调用、换不同关键词。回答只能依据工具结果，并引用结果编号或关系。"
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "混合检索（BM25 + 向量）本地知识库，返回相关原文片段。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词或问题"},
                    "k": {"type": "integer", "description": "返回片段数，默认 4"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_relations",
            "description": "查询本体图谱中某个实体的类型化关系（实体 --关系--> 实体）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "entity": {"type": "string", "description": "实体名，例如 BM25、向量检索"}
                },
                "required": ["entity"],
            },
        },
    },
]

chunks = load_chunks()
bm25 = BM25([tokenize(c["text"]) + tokenize(c["heading"]) for c in chunks])
dense_vectors = build_or_load_index(chunks)

ontology_triples: list[dict] = []
if ONTOLOGY_PATH.exists():
    ontology_triples = json.loads(
        ONTOLOGY_PATH.read_text(encoding="utf-8")
    )["triples"]

_result_counter = 0


def rrf_fuse(
    rankings: list[list[tuple[float, int]]], top_n: int
) -> list[tuple[float, int]]:
    scores: dict[int, float] = {}
    for ranked in rankings:
        for rank, (_, idx) in enumerate(ranked, 1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (RRF_K + rank)
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [(score, idx) for idx, score in ordered[:top_n]]


def hybrid_search(query: str, k: int) -> list[tuple[float, int]]:
    return rrf_fuse(
        [
            bm25.top_k(query, TOP_CANDIDATES),
            dense_search(query, dense_vectors, TOP_CANDIDATES),
        ],
        k,
    )


def search_docs(query: str, k: int = 4) -> str:
    global _result_counter
    k = max(1, min(int(k), 8))
    results = hybrid_search(query, k)
    blocks = []
    for _, idx in results:
        _result_counter += 1
        chunk = chunks[idx]
        blocks.append(
            f"[R{_result_counter}] 来源：{chunk['source']}（{chunk['heading']}）\n"
            f"{chunk['text']}"
        )
    return "\n\n".join(blocks) if blocks else "（没有检索到相关内容）"


def query_relations(entity: str) -> str:
    if not ontology_triples:
        return "错误：类型化图谱不存在，请先运行 03_ontology_rag.py"

    entity = entity.strip()
    lines = []
    for triple in ontology_triples:
        subject = triple["subject"]["name"]
        obj = triple["object"]["name"]
        if entity in subject or entity in obj:
            lines.append(
                f"{subject} [{triple['subject']['type']}] "
                f"--{triple['relation']}--> "
                f"{obj} [{triple['object']['type']}] "
                f"（来源：{triple['source']}）"
            )
    if not lines:
        return f"（图谱中没有找到与 {entity!r} 相关的关系）"
    return "\n".join(lines[:12])


TOOL_IMPLEMENTATIONS = {
    "search_docs": search_docs,
    "query_relations": query_relations,
}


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

    print("=" * 72)
    print("用户：", question)
    print("=" * 72)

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
            print(f"    调用：{name}({args_json})")
            result = execute_tool(name, args_json)
            preview = result if len(result) <= 180 else result[:180] + "…"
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
        "BM25 和向量检索各自擅长什么？混合检索如何结合它们？"
        "请同时用类型化关系说明它们之间的关系。"
    )
