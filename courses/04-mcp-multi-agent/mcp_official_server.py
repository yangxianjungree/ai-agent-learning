"""官方 MCP Python SDK 2.x 教学服务端（stdio）。

对比手写 mcp_server.py：这里使用 mcp.server.mcpserver.MCPServer，
协议握手、tools/resources/prompts 注册与 JSON-RPC 编解码由 SDK 负责。
"""

import ast
import math
import operator
from datetime import datetime
from zoneinfo import ZoneInfo

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from rag_common import BM25, load_chunks, tokenize

server = MCPServer(
    "course04-official-demo",
    version="0.1.0",
    instructions="Course 04 官方 MCP SDK 教学服务：时间、计算、内部语料检索。",
)

_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_FUNCTIONS = {"sqrt": math.sqrt, "abs": abs, "round": round}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        func = _FUNCTIONS.get(node.func.id)
        if func and len(node.args) == 1:
            return func(_eval(node.args[0]))
    raise ValueError(f"不支持的表达式：{ast.dump(node)}")


@server.tool()
def get_current_time(timezone: str = "Asia/Shanghai") -> str:
    """获取指定时区的当前日期和时间。"""
    return datetime.now(ZoneInfo(timezone)).strftime("%Y-%m-%d %H:%M:%S %Z")


@server.tool()
def calculate(expression: str) -> str:
    """计算简单算术表达式，例如 (12 + 3) * 4 或 sqrt(16)。"""
    try:
        tree = ast.parse(expression, mode="eval")
        value = _eval(tree)
    except Exception as error:
        raise ToolError(f"非法表达式：{error}") from error
    if value.is_integer():
        return str(int(value))
    return f"{value:.6f}".rstrip("0").rstrip(".")


@server.tool()
def search_corpus(query: str, k: int = 4) -> str:
    """在内部知识库语料中检索与查询最相关的 k 个分块。"""
    chunks = load_chunks()
    bm25 = BM25(
        [tokenize(chunk["text"]) + tokenize(chunk["heading"]) for chunk in chunks]
    )
    ranked = bm25.top_k(query, min(max(k, 1), 8))
    lines = []
    for rank, (score, index) in enumerate(ranked, 1):
        chunk = chunks[index]
        lines.append(
            f"[{rank}] {chunk['source']} / {chunk['heading']} "
            f"(score={score:.3f})\n{chunk['text'][:240]}"
        )
    return "\n\n".join(lines)


@server.resource("mcp://docs/guide", mime_type="text/plain")
def guide() -> str:
    """官方 SDK 服务端使用说明。"""
    return (
        "这是 Course 04 官方 MCP SDK 教学服务。\n"
        "工具：get_current_time / calculate / search_corpus。\n"
        "资源：mcp://docs/guide。\n"
        "提示：summarize_doc。"
    )


@server.prompt()
def summarize_doc(doc: str) -> str:
    """生成文档摘要提示词。"""
    return f"请用简洁中文总结以下文档，并列出 3 个要点：\n\n{doc}"


if __name__ == "__main__":
    server.run("stdio")
