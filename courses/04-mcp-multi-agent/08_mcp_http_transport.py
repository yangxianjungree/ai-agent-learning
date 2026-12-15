"""Lesson 08：官方 MCP SDK 的 streamable HTTP 传输

前面所有 MCP 都走 stdio（本地父子进程）。远程工具服务通常走 HTTP：
- MCP 2.x 推荐 streamable HTTP（旧版 HTTP+SSE 仍保留为 sse）
- 服务端：MCPServer.run("streamable-http", host, port) / streamable_http_app()
- 客户端：mcp.Client("http://127.0.0.1:<port>/mcp")

本课启动 mcp_official_http_server.py（端口 8013），对比：
1. streamable HTTP 下 tools/resources/prompts 全链路
2. 错误工具调用的 ToolError 结果
3. 与 stdio 传输的 20 次工具调用平均延迟

端口：8013（仅本地 127.0.0.1）；运行结束自动关闭子进程。

运行：
    uv run python 08_mcp_http_transport.py
"""

import asyncio
import importlib.metadata
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

from mcp import Client, StdioServerParameters

BASE_DIR = Path(__file__).resolve().parent
HTTP_SERVER_SCRIPT = BASE_DIR / "mcp_official_http_server.py"
STDIO_SERVER_SCRIPT = BASE_DIR / "mcp_official_server.py"
PORT = 8013
URL = f"http://127.0.0.1:{PORT}/mcp"
ROUNDS = 20


def result_text(result) -> str:
    return "\n".join(
        getattr(item, "text", "")
        for item in result.content
        if getattr(item, "text", None) is not None
    )


def wait_for_port(port: int, process: subprocess.Popen, timeout: float = 10.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process.poll() is not None:
            stderr = process.stderr.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP MCP 服务提前退出：{stderr[-500:]}")
        with socket.socket() as sock:
            sock.settimeout(0.2)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.1)
    raise RuntimeError(f"等待端口 {port} 超时")


async def main_async() -> None:
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        checks.append((name, condition, detail))
        print(f"  [{'PASS' if condition else 'FAIL'}] {name} {detail}")

    print("=" * 88)
    print(f"官方 MCP SDK streamable HTTP（mcp {importlib.metadata.version('mcp')}）")
    print(f"URL：{URL}（端口 {PORT}，仅本地）")
    print("=" * 88)

    server_process = subprocess.Popen(
        [sys.executable, str(HTTP_SERVER_SCRIPT)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        wait_for_port(PORT, server_process)
        print("HTTP 服务已启动")

        async with Client(URL) as client:
            print(f"server_info: {client.server_info.name} {client.server_info.version}")
            check(
                "HTTP 握手成功且 server_info 正确",
                client.server_info is not None
                and client.server_info.name == "course04-official-demo",
            )

            tools = (await client.list_tools()).tools
            tool_names = sorted(tool.name for tool in tools)
            check(
                "HTTP tools/list 返回 3 个工具",
                tool_names
                == ["calculate", "get_current_time", "search_corpus"],
                str(tool_names),
            )

            calc = await client.call_tool(
                "calculate", {"expression": "2 + 3 * 4"}
            )
            check(
                "HTTP tools/call calculate = 14",
                not calc.is_error and result_text(calc) == "14",
                result_text(calc),
            )

            try:
                bad = await client.call_tool(
                    "calculate", {"expression": "__import__('os').system('id')"}
                )
                rejected = bad.is_error
                bad_detail = result_text(bad)[:80]
            except Exception as error:
                rejected = True
                bad_detail = type(error).__name__
            check("HTTP 非法表达式被拒绝（ToolError）", rejected, bad_detail)

            now = await client.call_tool("get_current_time", {})
            check(
                "HTTP get_current_time 返回时间",
                bool(
                    re.search(
                        r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}",
                        result_text(now),
                    )
                ),
                result_text(now),
            )

            search = await client.call_tool(
                "search_corpus", {"query": "混合检索 RRF 怎么计算", "k": 2}
            )
            check(
                "HTTP search_corpus 检索到 RRF 语料",
                "RRF" in result_text(search)
                and "09-hybrid-search.md" in result_text(search),
                result_text(search)[:70].replace("\n", " "),
            )

            guide = await client.read_resource("mcp://docs/guide")
            guide_text = "\n".join(
                getattr(item, "text", "") for item in guide.contents
            )
            check(
                "HTTP resources/read 返回指南",
                "get_current_time" in guide_text,
                guide_text[:60].replace("\n", " "),
            )

            prompt = await client.get_prompt(
                "summarize_doc", {"doc": "HTTP 传输测试文档"}
            )
            prompt_text = "\n".join(
                getattr(message.content, "text", "")
                for message in prompt.messages
            )
            check(
                "HTTP prompts/get 渲染参数",
                "HTTP 传输测试文档" in prompt_text,
            )

            await client.call_tool("calculate", {"expression": "1 + 1"})
            started = time.perf_counter()
            for index in range(ROUNDS):
                await client.call_tool(
                    "calculate", {"expression": f"{index} + 1"}
                )
            http_ms = (time.perf_counter() - started) / ROUNDS * 1000

        stdio_params = StdioServerParameters(
            command=sys.executable,
            args=[str(STDIO_SERVER_SCRIPT)],
        )
        async with Client(stdio_params) as stdio_client:
            await stdio_client.call_tool("calculate", {"expression": "1 + 1"})
            started = time.perf_counter()
            for index in range(ROUNDS):
                await stdio_client.call_tool(
                    "calculate", {"expression": f"{index} + 1"}
                )
            stdio_ms = (time.perf_counter() - started) / ROUNDS * 1000
    finally:
        server_process.terminate()
        try:
            server_process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            server_process.kill()
            server_process.communicate()

    print("\n传输延迟（20 次 calculate 工具调用）")
    print(f"  stdio：{stdio_ms:.3f} ms/call")
    print(f"  streamable HTTP：{http_ms:.3f} ms/call（{http_ms / stdio_ms:.2f}×）")

    failed = [name for name, passed, _ in checks if not passed]
    print("\n" + "=" * 88)
    print(f"结果：{len(checks) - len(failed)}/{len(checks)} PASS")
    if failed:
        print("失败项：", failed)
        raise SystemExit(1)

    print(
        "\n说明：\n"
        "1. streamable HTTP 用单一 /mcp 端点承载请求/响应/流式事件，替代旧 HTTP+SSE；\n"
        "2. 本地 stdio 没有网络与序列化栈，延迟通常低于 HTTP（本次小样本对比）；\n"
        "3. 远程部署要加 TLS、鉴权/OAuth、Origin 校验、请求体大小限制与限流；\n"
        "4. 官方 SDK 支持 session/resumption、event store、进度通知与可观测性；\n"
        "5. 本课服务只绑定 127.0.0.1:8013，运行结束自动关闭，端口已登记在 README。"
    )


if __name__ == "__main__":
    asyncio.run(main_async())
