"""Course 04 教学 MCP 服务端

通过 stdio 暴露：
- tools：get_current_time / calculate / search_corpus
- resources：corpus://index、corpus://doc/<file>、notes://mcp
- prompts：summarize_doc / cited_answer

启动方式：不要直接 python 运行并手动输入——它使用 stdin/stdout 通信。
使用 01_tools_agent.py 等客户端脚本启动它。
"""

import ast
import operator
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from mcp_lite import MCPServer
from rag_common import BM25, DATA_DIR, load_chunks, tokenize

server = MCPServer("course04-mcp-server", "0.1.0")

chunks = load_chunks()
bm25 = BM25([tokenize(c["text"]) + tokenize(c["heading"]) for c in chunks])


# ---------- Tools ----------
@server.tool(
    "get_current_time",
    "获取指定时区的当前日期、时间和星期几。",
    {
        "type": "object",
        "properties": {
            "timezone": {
                "type": "string",
                "description": "IANA 时区名，例如 Asia/Shanghai、America/New_York",
            }
        },
        "required": [],
    },
)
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


@server.tool(
    "calculate",
    "计算算术表达式，支持 + - * / // % ** 和括号。",
    {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "要计算的算术表达式，例如 (24*3600 - 12*60)",
            }
        },
        "required": ["expression"],
    },
)
def calculate(expression: str) -> str:
    try:
        result = _eval_ast(ast.parse(expression, mode="eval").body)
    except (SyntaxError, ValueError, ZeroDivisionError, TypeError) as exc:
        return f"错误：无法计算 {expression!r}：{exc}"
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return str(result)


@server.tool(
    "search_corpus",
    "在本地 16 篇知识库文档中做 BM25 检索，返回相关片段。",
    {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "检索关键词或问题"},
            "k": {"type": "integer", "description": "返回片段数，默认 4，最大 8"},
        },
        "required": ["query"],
    },
)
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


# ---------- Resources ----------
MCP_PRIMER = """# MCP 速览

MCP（Model Context Protocol）用 JSON-RPC 把 Agent 与外部工具、数据连接起来。

- tools：可执行的动作，模型决定何时调用
- resources：可读取的数据，由客户端/应用决定何时读取
- prompts：可复用的提示模板
- 传输：本地 stdio，或远程 HTTP

工具调用由宿主执行；MCP 只负责发现与通信。
"""

index_lines = []
for path in sorted(DATA_DIR.glob("*.md")):
    text = path.read_text(encoding="utf-8")
    title = next(
        (line.lstrip("# ").strip() for line in text.splitlines() if line.startswith("#")),
        path.name,
    )
    index_lines.append(f"- corpus://doc/{path.name}  {title}")
    server.resource(
        f"corpus://doc/{path.name}",
        path.name,
        text,
        "text/markdown",
        title,
    )

server.resource(
    "corpus://index",
    "语料目录",
    "\n".join(index_lines),
    "text/plain",
    "16 篇知识库文档清单",
)
server.resource("notes://mcp", "MCP 速览", MCP_PRIMER, "text/markdown", "MCP 核心概念")


# ---------- Prompts ----------
def summarize_doc_prompt(doc: str) -> list[dict]:
    return [
        {
            "role": "user",
            "content": {
                "type": "text",
                "text": (
                    f"请阅读资源 corpus://doc/{doc}，用 3 条要点总结其内容。"
                    "只依据资源内容，不要编造。"
                ),
            },
        }
    ]


def cited_answer_prompt(question: str) -> list[dict]:
    return [
        {
            "role": "user",
            "content": {
                "type": "text",
                "text": (
                    f"请回答：{question}\n"
                    "只依据检索资料或资源，回答末尾列出引用来源。"
                ),
            },
        }
    ]


server.prompt(
    "summarize_doc",
    "总结一篇语料文档",
    [{"name": "doc", "description": "文档文件名，例如 09-hybrid-search.md", "required": True}],
    summarize_doc_prompt,
)
server.prompt(
    "cited_answer",
    "带引用的问答模板",
    [{"name": "question", "description": "要回答的问题", "required": True}],
    cited_answer_prompt,
)


if __name__ == "__main__":
    server.run()
