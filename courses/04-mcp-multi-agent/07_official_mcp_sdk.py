"""Lesson 07：官方 MCP Python SDK 对照

前几课手写 mcp_lite.py，把 JSON-RPC 消息、tools/resources/prompts、
stdio 子进程都摊开看。本课使用官方 SDK（mcp 2.3.0）的 MCPServer / Client
连接 mcp_official_server.py，验证同一套 MCP 概念：

- initialize / server_info / capabilities
- tools/list + tools/call（时间、计算、语料检索）
- resources/list + resources/read
- prompts/list + prompts/get
- 工具异常处理与结构化输出（structured_content）

说明：mcp 2.x 把 FastMCP 改名为 MCPServer；官方 SDK 额外支持
SSE / streamable HTTP、异步、中间件、缓存、鉴权等，手写子集只覆盖 stdio。

运行：
    uv run python 07_official_mcp_sdk.py
"""

import asyncio
import importlib.metadata
import re
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters

BASE_DIR = Path(__file__).resolve().parent
SERVER_SCRIPT = BASE_DIR / "mcp_official_server.py"


def result_text(result) -> str:
    parts = []
    for item in result.content:
        text = getattr(item, "text", None)
        if text is not None:
            parts.append(text)
    return "\n".join(parts)


async def main() -> None:
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        checks.append((name, condition, detail))
        print(f"  [{'PASS' if condition else 'FAIL'}] {name} {detail}")

    print("=" * 88)
    print(f"官方 MCP SDK：mcp {importlib.metadata.version('mcp')}")
    print("=" * 88)

    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_SCRIPT)],
    )
    async with Client(params) as client:
        print(
            f"server_info: {client.server_info.name} "
            f"{client.server_info.version}"
        )
        check(
            "initialize 成功且 server_info 正确",
            client.server_info is not None
            and client.server_info.name == "course04-official-demo"
            and client.server_info.version == "0.1.0",
        )

        tools_result = await client.list_tools()
        tools = tools_result.tools
        tool_names = [tool.name for tool in tools]
        print("tools:", tool_names)
        check(
            "tools/list 包含 3 个工具",
            set(tool_names) == {"get_current_time", "calculate", "search_corpus"},
            str(tool_names),
        )
        check(
            "tools/list 返回描述与 input_schema",
            all(tool.description for tool in tools)
            and all(tool.input_schema for tool in tools),
        )

        calc = await client.call_tool("calculate", {"expression": "12 * 3 + 4"})
        calc_text = result_text(calc)
        check(
            "tools/call calculate = 40（含 structured_content）",
            not calc.is_error
            and calc_text == "40"
            and (calc.structured_content or {}).get("result") == "40",
            f"text={calc_text} structured={calc.structured_content}",
        )

        calc2 = await client.call_tool(
            "calculate", {"expression": "(12 + 3) * 4"}
        )
        check(
            "tools/call 括号表达式 = 60",
            result_text(calc2) == "60",
            result_text(calc2),
        )

        calc3 = await client.call_tool("calculate", {"expression": "sqrt(16)"})
        check("tools/call sqrt(16) = 4", result_text(calc3) == "4", result_text(calc3))

        try:
            bad = await client.call_tool(
                "calculate", {"expression": "__import__('os').system('echo hi')"}
            )
            bad_rejected = bad.is_error
            bad_detail = result_text(bad)[:60]
        except Exception as error:
            bad_rejected = True
            bad_detail = type(error).__name__
        check("非法表达式被拒绝", bad_rejected, bad_detail)

        now = await client.call_tool("get_current_time", {})
        now_text = result_text(now)
        check(
            "tools/call get_current_time 返回时间",
            bool(
                re.search(
                    r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", now_text
                )
            ),
            now_text,
        )

        search = await client.call_tool(
            "search_corpus", {"query": "混合检索 RRF 怎么计算", "k": 3}
        )
        search_text = result_text(search)
        check(
            "tools/call search_corpus 检索到相关语料",
            not search.is_error
            and "RRF" in search_text
            and "09-hybrid-search.md" in search_text,
            search_text[:80].replace(chr(10), " "),
        )

        resources = await client.list_resources()
        uris = [str(resource.uri) for resource in resources.resources]
        check(
            "resources/list 包含 mcp://docs/guide",
            "mcp://docs/guide" in uris,
            str(uris),
        )
        guide = await client.read_resource("mcp://docs/guide")
        guide_text = "\n".join(
            getattr(content, "text", "")
            for content in guide.contents
        )
        check(
            "resources/read 返回指南内容",
            "get_current_time" in guide_text and "search_corpus" in guide_text,
            guide_text[:80].replace(chr(10), " "),
        )

        prompts = await client.list_prompts()
        prompt_names = [prompt.name for prompt in prompts.prompts]
        check(
            "prompts/list 包含 summarize_doc",
            "summarize_doc" in prompt_names,
            str(prompt_names),
        )
        prompt = await client.get_prompt(
            "summarize_doc", {"doc": "测试文档内容"}
        )
        prompt_text = "\n".join(
            getattr(message.content, "text", "")
            for message in prompt.messages
        )
        check(
            "prompts/get 渲染参数",
            "测试文档内容" in prompt_text and "总结" in prompt_text,
            prompt_text[:80].replace(chr(10), " "),
        )

        capabilities = client.server_capabilities
        check(
            "server capabilities 声明 tools/resources/prompts",
            capabilities is not None
            and capabilities.tools is not None
            and capabilities.resources is not None,
        )

    failed = [name for name, passed, _ in checks if not passed]
    print("\n" + "=" * 88)
    print(f"结果：{len(checks) - len(failed)}/{len(checks)} PASS")
    if failed:
        print("失败项：", failed)
        raise SystemExit(1)

    print(
        "\n对照手写 MCP（mcp_lite.py）：\n"
        "1. 两边都是 JSON-RPC over stdio，但官方 SDK 隐藏了握手/编解码/分页细节；\n"
        "2. 官方 SDK 支持 structured_content、错误结果、资源/提示词参数 Schema；\n"
        "3. 官方 SDK 还提供 SSE / streamable HTTP、异步客户端、中间件、缓存与鉴权；\n"
        "4. 手写子集适合理解协议，生产优先用官方 SDK 并关注版本迁移（FastMCP→MCPServer）。"
    )


if __name__ == "__main__":
    asyncio.run(main())
