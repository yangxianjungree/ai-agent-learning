"""Lesson 03：规划者-执行者（Planner-Executor）多 Agent

一个 Agent 负责拆解任务，另一个 Agent 按步骤执行，工具来自 MCP 服务端：

    规划者：任务 → JSON 步骤列表
    执行者：每一步 → 调用 MCP 工具 → 该步骤结果
    总结者：所有步骤结果 → 最终回答

多 Agent 不是免费的：角色拆分增加调用次数、延迟与上下文传递成本。
本脚本会统计总调用次数和 token 消耗，便于和第 01 课的单 Agent 对比。

运行：
    uv run python 03_planner_executor.py
"""

import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from mcp_lite import MCPClient, mcp_result_text, to_openai_tools

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("LLM_API_KEY", "ollama"),
)
MODEL = os.getenv("LLM_MODEL", "qwen3:8b")

SERVER_SCRIPT = Path(__file__).parent / "mcp_server.py"
TASK = (
    "请查北京现在时间；计算从此刻到明天 0 点还有多少分钟；"
    "最后写一句简短的学习提醒。"
)

call_count = 0
token_count = 0


def chat(messages: list[dict], tools: list[dict] | None = None):
    global call_count, token_count
    kwargs = {"model": MODEL, "messages": messages}
    if tools:
        kwargs["tools"] = tools
    response = client.chat.completions.create(**kwargs)
    call_count += 1
    if response.usage and response.usage.total_tokens:
        token_count += response.usage.total_tokens
    return response


def make_plan(task: str) -> list[str]:
    response = chat(
        [
            {
                "role": "system",
                "content": (
                    "你是一个任务规划者。把任务拆成 2 到 3 个可顺序执行的步骤。"
                    "只输出 JSON 数组，元素格式 {\"step\":1,\"goal\":\"...\"}。 /no_think"
                ),
            },
            {"role": "user", "content": task},
        ]
    )
    text = response.choices[0].message.content or ""
    match = re.search(r"\[.*\]", text, re.S)
    if match:
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            data = []
        goals = [
            str(item.get("goal", "")).strip()
            for item in data
            if isinstance(item, dict) and item.get("goal")
        ]
        if goals:
            return goals[:4]

    print("（规划输出无法解析，使用后备计划）")
    return [
        "查询北京当前时间",
        "计算从此刻到明天 0 点还有多少分钟",
        "写一句学习提醒",
    ]


def execute_step(
    task: str,
    plan: list[str],
    prior_results: list[str],
    goal: str,
    mcp: MCPClient,
    openai_tools: list[dict],
) -> str:
    plan_text = "\n".join(f"{i}. {g}" for i, g in enumerate(plan, 1))
    prior_text = (
        "\n".join(f"- 步骤 {i}: {r}" for i, r in enumerate(prior_results, 1))
        or "（无）"
    )
    messages = [
        {
            "role": "system",
            "content": (
                "你是一个执行者。根据当前步骤目标调用工具完成任务，"
                "只输出该步骤的结果。 /no_think"
            ),
        },
        {
            "role": "user",
            "content": (
                f"总任务：{task}\n\n完整计划：\n{plan_text}\n\n"
                f"已完成结果：\n{prior_text}\n\n当前步骤：{goal}"
            ),
        },
    ]

    for _ in range(3):
        response = chat(messages, tools=openai_tools)
        msg = response.choices[0].message
        if not msg.tool_calls:
            return msg.content or "（无输出）"
        messages.append(msg)
        for call in msg.tool_calls:
            name = call.function.name
            try:
                arguments = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {}
            print(f"    MCP tools/call → {name}({arguments})")
            result = mcp.call_tool(name, arguments)
            text = mcp_result_text(result)
            print(f"    ← {text[:140]}")
            messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": text}
            )

    return "（该步骤未完成）"


def main() -> None:
    with MCPClient(SERVER_SCRIPT) as mcp:
        mcp.initialize()
        openai_tools = to_openai_tools(mcp.list_tools())

        print("=" * 72)
        print("任务：", TASK)
        print("=" * 72)

        plan = make_plan(TASK)
        print("\n[规划者的计划]")
        for i, goal in enumerate(plan, 1):
            print(f"  {i}. {goal}")

        results: list[str] = []
        for i, goal in enumerate(plan, 1):
            print(f"\n--- 执行步骤 {i}：{goal} ---")
            result = execute_step(TASK, plan, results, goal, mcp, openai_tools)
            results.append(result)
            print("  步骤结果：", result.strip()[:200])

        steps_text = "\n\n".join(
            f"步骤 {i}（{goal}）：\n{result}"
            for i, (goal, result) in enumerate(zip(plan, results), 1)
        )
        final = chat(
            [
                {
                    "role": "system",
                    "content": "你是一个总结者，用中文简洁回答。 /no_think",
                },
                {
                    "role": "user",
                    "content": (
                        f"任务：{TASK}\n\n各步骤结果：\n{steps_text}\n\n"
                        "请综合成最终回答，保留关键数字与提醒。"
                    ),
                },
            ]
        )

        print("\n" + "=" * 72)
        print("[最终回答]")
        print(final.choices[0].message.content)
        print("\n[成本]")
        print(f"  模型调用次数：{call_count}")
        print(f"  token 总量：{token_count}")
        print(
            "  对比：第 01 课的单 Agent 只调用一次工具循环；"
            "多 Agent 用更多调用换结构化分工。"
        )


if __name__ == "__main__":
    main()
