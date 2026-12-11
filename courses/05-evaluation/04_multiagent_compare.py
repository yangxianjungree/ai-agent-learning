"""Lesson 04：单 Agent vs 规划者-执行者 vs 主管-评审

同一套语料、同一组任务，比较三种编排：
1. 单 Agent + 检索工具
2. 规划者-执行者
3. 主管-研究员-写手-评审

记录：LLM 评审质量分、引用数、模型调用次数、token、墙钟时间。
小样本演示，重点是「用数据比较」，不是给某个架构下最终结论。

运行：
    uv run python 04_multiagent_compare.py
"""

import json
import os
import re
import time

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

from dense_retrieval import QUERY_INSTRUCTION, build_or_load_index, embed_texts
from rag_common import BM25, load_chunks, tokenize

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("LLM_API_KEY", "ollama"),
)
MODEL = os.getenv("LLM_MODEL", "qwen3:8b")

TOP_K = 4
RRF_K = 60
TASKS = [
    "混合检索里的 RRF 怎么计算？它和 BM25、向量检索是什么关系？",
    "给 Agent 文件权限时应该做哪些安全措施？这些思路和 MCP 的权限控制有什么相通之处？",
]

chunks = load_chunks()
vectors = build_or_load_index(chunks)
bm25 = BM25([tokenize(c["text"]) + tokenize(c["heading"]) for c in chunks])

stats = {"calls": 0, "tokens": 0}

SYSTEM = "你是一个会检索的助手，只依据检索结果回答并标注来源编号。 /no_think"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_corpus",
            "description": "在本地知识库中做混合检索（BM25 + 向量）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词或问题"},
                    "k": {"type": "integer", "description": "返回片段数，默认 4"},
                },
                "required": ["query"],
            },
        },
    }
]


def chat(messages: list[dict], tools: list[dict] | None = None) -> str:
    kwargs = {"model": MODEL, "messages": messages, "temperature": 0.2}
    if tools:
        kwargs["tools"] = tools
    response = client.chat.completions.create(**kwargs)
    stats["calls"] += 1
    if response.usage and response.usage.total_tokens:
        stats["tokens"] += response.usage.total_tokens
    return response.choices[0].message.content or ""


def hybrid_search(query: str, k: int = TOP_K) -> list[tuple[float, int]]:
    query_vector = embed_texts([QUERY_INSTRUCTION + query])[0]
    dense_scores = vectors @ query_vector
    dense_order = np.argsort(-dense_scores)[: k * 2]
    dense_ranked = [(float(dense_scores[i]), int(i)) for i in dense_order]
    bm25_ranked = bm25.top_k(query, k * 2)

    scores: dict[int, float] = {}
    for ranked, weight in [(bm25_ranked, 2.0), (dense_ranked, 1.0)]:
        for rank, (_, idx) in enumerate(ranked, 1):
            scores[idx] = scores.get(idx, 0.0) + weight / (RRF_K + rank)
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [(score, idx) for idx, score in ordered[:k]]


def execute_tool(name: str, arguments_json: str) -> str:
    if name != "search_corpus":
        return f"未知工具：{name}"
    try:
        arguments = json.loads(arguments_json or "{}")
    except json.JSONDecodeError as exc:
        return f"参数不是合法 JSON：{exc}"
    results = hybrid_search(
        arguments.get("query", ""), int(arguments.get("k", TOP_K))
    )
    blocks = []
    for rank, (_, idx) in enumerate(results, 1):
        block = chunks[idx]
        blocks.append(
            f"[{rank}] 来源：{block['source']}（{block['heading']}）\n{block['text']}"
        )
    return "\n\n".join(blocks) if blocks else "（无结果）"


def agent_loop(system: str, question: str, max_rounds: int = 4) -> str:
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]
    for _ in range(max_rounds):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            temperature=0.2,
        )
        stats["calls"] += 1
        if response.usage and response.usage.total_tokens:
            stats["tokens"] += response.usage.total_tokens
        msg = response.choices[0].message
        if not msg.tool_calls:
            return msg.content or ""
        messages.append(msg)
        for call in msg.tool_calls:
            result = execute_tool(call.function.name, call.function.arguments)
            messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": result}
            )
    return "（未完成）"


def single_agent(question: str) -> str:
    return agent_loop(SYSTEM, question, max_rounds=3)


def planner_executor(question: str) -> str:
    plan_text = chat(
        [
            {
                "role": "system",
                "content": (
                    "你是规划者。把任务拆成 2 个步骤，只输出 JSON 数组，"
                    '元素格式 {"step":1,"goal":"..."}。 /no_think'
                ),
            },
            {"role": "user", "content": question},
        ]
    )
    match = re.search(r"\[.*\]", plan_text, re.S)
    goals = []
    if match:
        try:
            data = json.loads(match.group(0))
            goals = [
                str(item.get("goal", "")).strip()
                for item in data
                if isinstance(item, dict) and item.get("goal")
            ]
        except json.JSONDecodeError:
            goals = []
    if not goals:
        goals = ["检索与问题相关的资料", "根据资料写出带引用的答案"]

    results = []
    for goal in goals[:2]:
        prior = "\n".join(f"- {r}" for r in results) or "（无）"
        results.append(
            agent_loop(
                "你是执行者，只完成当前步骤，输出该步骤结果。 /no_think",
                f"任务：{question}\n已完成：\n{prior}\n当前步骤：{goal}",
                max_rounds=2,
            )
        )

    joined = "\n\n".join(
        f"步骤：{goal}\n结果：{result}"
        for goal, result in zip(goals[:2], results)
    )
    return chat(
        [
            {
                "role": "system",
                "content": "你是总结者，用中文简洁回答。 /no_think",
            },
            {
                "role": "user",
                "content": f"任务：{question}\n\n{joined}\n\n请综合成最终答案。",
            },
        ]
    )


def supervisor_reviewer(question: str) -> str:
    evidence = agent_loop(
        "你是研究员。先检索资料，再给出带来源编号的证据摘要。 /no_think",
        question,
        max_rounds=2,
    )
    draft = chat(
        [
            {
                "role": "system",
                "content": "你是写手，根据证据写 4-6 句答案并标注引用。 /no_think",
            },
            {
                "role": "user",
                "content": f"问题：{question}\n\n证据：\n{evidence}",
            },
        ]
    )
    review_text = chat(
        [
            {
                "role": "system",
                "content": "你是评审，只输出 JSON。 /no_think",
            },
            {
                "role": "user",
                "content": (
                    f"问题：{question}\n\n证据：\n{evidence}\n\n草稿：\n{draft}\n\n"
                    '只输出 JSON：{"verdict":"PASS"或"REVISE","issues":["..."]}'
                ),
            },
        ]
    )
    match = re.search(r"\{.*\}", review_text, re.S)
    review = {}
    if match:
        try:
            review = json.loads(match.group(0))
        except json.JSONDecodeError:
            review = {}
    if review.get("verdict") == "REVISE":
        issues = "\n".join(f"- {issue}" for issue in review.get("issues", []))
        draft = chat(
            [
                {
                    "role": "system",
                    "content": "你是写手，根据评审意见修订答案。 /no_think",
                },
                {
                    "role": "user",
                    "content": f"问题：{question}\n\n证据：\n{evidence}\n\n"
                    f"评审意见：\n{issues}\n\n请给出修订后的答案。",
                },
            ]
        )
    return draft


def build_reference(question: str) -> str:
    results = hybrid_search(question, 6)
    return "\n\n".join(
        f"[{rank}] 来源：{chunks[idx]['source']}（{chunks[idx]['heading']}）\n"
        f"{chunks[idx]['text']}"
        for rank, (_, idx) in enumerate(results, 1)
    )


def judge(question: str, context: str, answer: str) -> dict:
    prompt = (
        f"问题：{question}\n\n参考资料：\n{context}\n\n答案：\n{answer}\n\n"
        "评分：faithfulness（1-5，是否有资料依据）、relevance（1-5，是否切题）、"
        "citation_ok（true/false）。只输出 JSON。"
    )
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "你是严格的评审，只输出 JSON。 /no_think"},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
    )
    text = response.choices[0].message.content or ""
    match = re.search(r"\{.*\}", text, re.S)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return {"faithfulness": None, "relevance": None, "citation_ok": None}


def main() -> None:
    systems = [
        ("单 Agent", single_agent),
        ("规划者-执行者", planner_executor),
        ("主管-评审", supervisor_reviewer),
    ]

    references = {task: build_reference(task) for task in TASKS}
    rows = []

    print("=" * 90)
    print("单 Agent vs 多 Agent（2 个任务，小样本演示）")
    print("=" * 90)

    for task_index, task in enumerate(TASKS, 1):
        print(f"\n任务 {task_index}：{task}")
        for name, fn in systems:
            stats["calls"] = 0
            stats["tokens"] = 0
            start = time.perf_counter()
            answer = fn(task)
            elapsed = time.perf_counter() - start
            score = judge(task, references[task], answer)
            citations = len(re.findall(r"\[\d+\]", answer))
            fidelity = score.get("faithfulness")
            relevance = score.get("relevance")
            quality = (
                (fidelity + relevance) / 2
                if isinstance(fidelity, (int, float))
                and isinstance(relevance, (int, float))
                else None
            )
            rows.append(
                (
                    name,
                    task_index,
                    quality,
                    citations,
                    stats["calls"],
                    stats["tokens"],
                    elapsed,
                )
            )
            q_text = f"{quality:.1f}" if quality is not None else "?"
            print(
                f"  {name:<12} 质量={q_text} 引用={citations} "
                f"调用={stats['calls']} tokens={stats['tokens']} "
                f"耗时={elapsed:.1f}s"
            )

    print("\n" + "=" * 90)
    print("明细")
    print("=" * 90)
    print(
        f"{'系统':<14} {'任务':>4} {'质量':>5} {'引用':>4} "
        f"{'调用':>4} {'tokens':>7} {'秒':>6}"
    )
    print("-" * 90)
    for name, task_index, quality, citations, calls, tokens, elapsed in rows:
        q_text = f"{quality:.1f}" if quality is not None else "?"
        print(
            f"{name:<14} {task_index:>4} {q_text:>5} {citations:>4} "
            f"{calls:>4} {tokens:>7} {elapsed:>6.1f}"
        )

    print("\n" + "=" * 90)
    print("按系统汇总（质量取平均）")
    print("=" * 90)
    summaries = []
    for name, _ in systems:
        subset = [row for row in rows if row[0] == name]
        qualities = [row[2] for row in subset if row[2] is not None]
        avg_quality = sum(qualities) / len(qualities) if qualities else float("nan")
        avg_calls = sum(row[4] for row in subset) / len(subset)
        avg_tokens = sum(row[5] for row in subset) / len(subset)
        avg_seconds = sum(row[6] for row in subset) / len(subset)
        summaries.append((name, avg_quality, avg_calls, avg_tokens, avg_seconds))
        print(
            f"  {name:<14} 质量={avg_quality:.2f}  "
            f"调用={avg_calls:.1f}  tokens={avg_tokens:.0f}  "
            f"耗时={avg_seconds:.1f}s"
        )

    best_quality = max(summaries, key=lambda item: item[1])
    cheapest = min(summaries, key=lambda item: (item[2], item[3], item[4]))
    print(f"\n本次质量最高：{best_quality[0]}（{best_quality[1]:.2f}）")
    print(f"本次最省调用：{cheapest[0]}（{cheapest[2]:.1f} 次）")
    if best_quality[0] == cheapest[0]:
        print(
            "同一系统同时占优——在这 2 个任务上，"
            "多 Agent 没有用额外调用证明自己的价值。"
        )

    lax = [
        row
        for row in rows
        if row[3] == 0 and row[2] is not None and row[2] >= 4.5
    ]
    if lax:
        print(
            f"\n注意：有 {len(lax)} 次答案没有任何引用却拿到 ≥4.5 的质量分，"
            "说明评审可能忽略「缺少引用」这类问题；"
            "质量分必须和引用规则检查一起看。"
        )

    print(
        "\n注意：\n"
        "1. 只有 2 个任务，指标噪声很大，不能据此断定架构优劣；\n"
        "2. 多 Agent 通常用更多调用和 token 换结构化分工；\n"
        "3. 本机只有一块 GPU，Ollama 会串行执行请求，"
        "并行编排不一定降低墙钟时间——并行收益取决于工具 I/O 或模型副本。"
    )


if __name__ == "__main__":
    main()
