"""带追踪的 Agent 核心：模型调用、工具执行、agent loop。

所有模型与工具调用都包在 tracer.span 里，产生的 trace 会写入 logs/traces.jsonl。
"""

import ast
import json
import operator
import os
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import load_dotenv
from openai import OpenAI

from rag_common import BM25, load_chunks, tokenize
from tracing import Tracer

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("LLM_API_KEY", "ollama"),
)
MODEL = os.getenv("LLM_MODEL", "qwen3:8b")

chunks = load_chunks()
bm25 = BM25([tokenize(c["text"]) + tokenize(c["heading"]) for c in chunks])

SYSTEM_PROMPT = (
    "你是一个会使用工具的助手，用中文回答。"
    "涉及时间必须调用 get_current_time；涉及算术必须调用 calculate；"
    "涉及知识库内容时调用 search_corpus。 /no_think"
)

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
                        "description": "IANA 时区名，例如 Asia/Shanghai",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "计算算术表达式，支持 + - * / // % ** 和括号。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "算术表达式，例如 (24*3600 - 12*60)",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_corpus",
            "description": "在本地知识库中做 BM25 检索，返回相关片段。",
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
]


def get_current_time(timezone: str = "Asia/Shanghai") -> str:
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
    except (SyntaxError, ValueError, ZeroDivisionError, TypeError) as exc:
        return f"错误：无法计算 {expression!r}：{exc}"
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return str(result)


def search_corpus(query: str, k: int = 4) -> str:
    k = max(1, min(int(k), 8))
    results = bm25.top_k(query, k)
    blocks = []
    for rank, (_, idx) in enumerate(results, 1):
        chunk = chunks[idx]
        blocks.append(
            f"[{rank}] 来源：{chunk['source']}（{chunk['heading']}）\n{chunk['text']}"
        )
    return "\n\n".join(blocks) if blocks else "（没有检索到相关内容）"


TOOL_IMPLEMENTATIONS = {
    "get_current_time": get_current_time,
    "calculate": calculate,
    "search_corpus": search_corpus,
}


def execute_tool(name: str, arguments_json: str, tracer: Tracer) -> str:
    with tracer.span("tool.call", tool=name, args=arguments_json[:160]) as span:
        func = TOOL_IMPLEMENTATIONS.get(name)
        if func is None:
            result = f"错误：未知工具 {name!r}"
            span["status"] = "error"
            span["attrs"]["tool_error"] = result
            return result

        try:
            arguments = json.loads(arguments_json) if arguments_json else {}
        except json.JSONDecodeError as exc:
            result = f"错误：参数不是合法 JSON：{exc}"
            span["status"] = "error"
            span["attrs"]["tool_error"] = result
            return result

        try:
            result = str(func(**arguments))
        except Exception as exc:  # noqa: BLE001 - 工具错误回传给模型
            result = f"错误：工具执行失败：{exc}"
            span["status"] = "error"
            span["attrs"]["tool_error"] = str(exc)

        span["attrs"]["result_preview"] = result[:200]
        return result


def chat(messages: list[dict], tracer: Tracer, tools: list[dict] | None = None):
    with tracer.span("llm.call", model=MODEL, with_tools=bool(tools)) as span:
        kwargs = {"model": MODEL, "messages": messages}
        if tools:
            kwargs["tools"] = tools
        response = client.chat.completions.create(**kwargs)
        usage = response.usage
        if usage:
            span["attrs"]["prompt_tokens"] = usage.prompt_tokens
            span["attrs"]["completion_tokens"] = usage.completion_tokens
        span["attrs"]["finish_reason"] = response.choices[0].finish_reason
    return response


def run_agent(question: str, tracer: Tracer, max_iterations: int = 6) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    for _ in range(max_iterations):
        response = chat(messages, tracer, tools=TOOLS)
        msg = response.choices[0].message
        if not msg.tool_calls:
            answer = msg.content or ""
            tracer.finish(answer)
            return answer

        messages.append(msg)
        for call in msg.tool_calls:
            result = execute_tool(call.function.name, call.function.arguments, tracer)
            messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": result}
            )

    answer = "（达到最大轮数，未完成）"
    tracer.finish(answer)
    return answer
