"""Demo 03：完整的 agent loop —— 模型自主决定多轮工具调用

Demo 02 只做了"一次往返"：模型调一次工具，我们回传一次结果。
这个 demo 把它放进 while 循环：

    调模型 → 有 tool_calls？ → 执行工具、追加结果 → 再调模型
           → 没有 tool_calls？ → 结束，输出最终回答

模型自己决定：调用哪个工具、调用几次、什么时候停。
我们只负责：提供工具、执行、回传、以及设置最大轮数兜底。

运行：
    uv run python 03_agent_loop.py
"""

import ast
import json
import operator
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

MAX_ITERATIONS = 10  # 防止模型失控时无限循环

SYSTEM_PROMPT = (
    "你是一个会用工具的助手，用中文回答。"
    "任何涉及当前时间的问题必须调用 get_current_time，不要猜测；"
    "任何算术运算必须调用 calculate，不要心算。"
    "你可以连续调用工具，直到能给出最终答案。"
)

# ① 两个工具：获取时间 + 计算器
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
                        "description": "IANA 时区名，例如 Asia/Shanghai、America/New_York",
                    }
                },
                "required": ["timezone"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "计算一个算术表达式，支持 + - * / // % ** 和括号，例如 (24*3600 - 12*60)。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "要计算的算术表达式，例如 '(24-12)*3600'",
                    }
                },
                "required": ["expression"],
            },
        },
    },
]


# ② 工具实现
def get_current_time(timezone: str) -> str:
    try:
        now = datetime.now(ZoneInfo(timezone))
    except ZoneInfoNotFoundError:
        return f"错误：未知时区 {timezone!r}"
    weekdays = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
    return now.strftime("%Y-%m-%d %H:%M:%S") + " " + weekdays[now.weekday()]


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


def _eval_ast(node: ast.AST) -> float:
    """只允许数字和算术运算，绝不使用 eval()。"""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](_eval_ast(node.left), _eval_ast(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _eval_ast(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    raise ValueError(f"不支持的表达式节点：{type(node).__name__}")


def calculate(expression: str) -> str:
    try:
        result = _eval_ast(ast.parse(expression, mode="eval").body)
    except (SyntaxError, ValueError, ZeroDivisionError, TypeError) as e:
        return f"错误：无法计算 {expression!r}：{e}"
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return str(result)


TOOL_IMPLEMENTATIONS = {
    "get_current_time": get_current_time,
    "calculate": calculate,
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


# ③ 核心：agent loop
def run_agent(question: str) -> None:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    print("=" * 60)
    print("用户：", question)
    print("=" * 60)

    for step in range(1, MAX_ITERATIONS + 1):
        print(f"\n--- 第 {step} 轮：请求模型 ---")

        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
        )
        msg = response.choices[0].message

        if response.usage:
            print(f"    usage: prompt={response.usage.prompt_tokens} "
                  f"completion={response.usage.completion_tokens}")

        # 停止条件：模型不再要求调用工具
        if not msg.tool_calls:
            print("    模型没有再调用工具 → 循环结束")
            print("\n[最终回答]")
            print(msg.content)
            return

        # 把模型这一轮的 assistant 消息（含 tool_calls）放回历史
        messages.append(msg)

        # 执行本轮所有工具调用（可能并行多个）
        for call in msg.tool_calls:
            name = call.function.name
            args_json = call.function.arguments
            print(f"    调用工具: {name}({args_json})")
            result = execute_tool(name, args_json)
            print(f"    工具结果: {result}")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": result,
                }
            )

    print(f"\n⚠️ 达到最大轮数 {MAX_ITERATIONS}，强制停止（防止死循环）。")


if __name__ == "__main__":
    run_agent(
        "现在是北京时间几点？请用 calculate 计算从此刻到明天 0 点还有多少秒，"
        "再把结果换算成分钟。最后总结给我。"
    )
