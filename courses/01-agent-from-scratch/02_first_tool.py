"""Demo 02：第一个工具调用 —— tool_use ↔ tool_result 完整往返

学习目标：
1. 用 JSON Schema 向模型描述一个工具
2. 看懂模型如何返回 tool_calls（工具名 + 参数）
3. 在本地执行工具，把结果以 role=tool 的消息发回
4. 得到模型的最终回答

关键点：模型自己不会执行任何代码，它只是"要求"我们执行；
真正的执行发生在我们自己的程序里——这是 agent 与普通聊天机器人的根本区别。

运行：
    uv run python 02_first_tool.py
"""

import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("LLM_API_KEY", "ollama"),
)
MODEL = os.getenv("LLM_MODEL", "qwen3:8b")

SYSTEM_PROMPT = (
    "你是一个简洁的助手，用中文回答。"
    "涉及当前时间或日期时必须调用 get_current_time 工具，不要凭空猜测。"
)

# ① 工具声明：名字、用途、参数（JSON Schema）
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取指定时区的当前日期、时间和星期几。",
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone": {
                        "type": "string",
                        "description": "IANA 时区名，例如 Asia/Shanghai、America/New_York、Europe/London",
                    }
                },
                "required": ["timezone"],
            },
        },
    }
]


# ② 工具的真正实现：在本地执行
def get_current_time(timezone: str) -> str:
    try:
        now = datetime.now(ZoneInfo(timezone))
    except ZoneInfoNotFoundError:
        return f"错误：未知时区 {timezone!r}，请使用 IANA 时区名，例如 Asia/Shanghai"
    weekdays = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
    return now.strftime("%Y-%m-%d %H:%M:%S") + " " + weekdays[now.weekday()]


TOOL_IMPLEMENTATIONS = {"get_current_time": get_current_time}


def execute_tool(name: str, arguments_json: str) -> str:
    """解析模型给的 JSON 参数，调用对应的本地函数。"""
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


def main() -> None:
    question = "现在北京时间是几点？今天星期几？"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    print("=" * 60)
    print("用户：", question)
    print("=" * 60)

    # ③ 第一次请求：带上工具定义
    first = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=TOOLS,
    )
    assistant_msg = first.choices[0].message
    print("\n[第一次响应] 模型返回：")
    print("  content:", repr(assistant_msg.content))
    print("  tool_calls:", assistant_msg.tool_calls)

    if not assistant_msg.tool_calls:
        print("\n模型没有调用工具，直接回答：", assistant_msg.content)
        return

    # ④ 把 assistant 消息（含 tool_calls）放回历史
    messages.append(assistant_msg)

    # ⑤ 逐个执行工具，并把结果作为 role=tool 消息追加
    for call in assistant_msg.tool_calls:
        name = call.function.name
        args_json = call.function.arguments
        print(f"\n[本地执行] {name}({args_json})")
        result = execute_tool(name, args_json)
        print(f"[工具结果] {result}")
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call.id,
                "content": result,
            }
        )

    # ⑥ 第二次请求：模型基于工具结果给出最终回答
    print("\n[第二次请求] 把工具结果发回给模型……")
    second = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=TOOLS,
    )
    print("\n[最终回答]")
    print(second.choices[0].message.content)


if __name__ == "__main__":
    main()
