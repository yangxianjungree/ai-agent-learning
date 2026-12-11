"""Lesson 01：Agent 通过 MCP 使用工具

流程：
1. 客户端启动 mcp_server.py 子进程（stdio）
2. initialize 握手
3. tools/list 发现工具
4. 把 MCP 工具 Schema 转成模型可用的 tools
5. 模型请求调用时，客户端发 tools/call，把结果回传

模型始终不知道 MCP 的存在——它只看到工具调用协议；
MCP 是宿主与工具服务之间的连接层。

运行：
    uv run python 01_tools_agent.py
"""

import json
import os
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
MAX_ITERATIONS = 8

SYSTEM_PROMPT = (
    "你是一个会使用工具的助手，用中文回答。"
    "涉及当前时间必须调用 get_current_time；涉及算术必须调用 calculate。"
)


def main() -> None:
    with MCPClient(SERVER_SCRIPT) as mcp:
        info = mcp.initialize()
        print("=" * 70)
        print("MCP 握手完成")
        print("  server:", info.get("serverInfo"))
        print("  protocol:", info.get("protocolVersion"))

        mcp_tools = mcp.list_tools()
        print("  tools:", [tool["name"] for tool in mcp_tools])

        openai_tools = to_openai_tools(mcp_tools)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "现在是北京时间几点？"
                    "请用 calculate 计算从此刻到明天 0 点还有多少分钟。"
                ),
            },
        ]

        print("=" * 70)
        for step in range(1, MAX_ITERATIONS + 1):
            print(f"\n--- 第 {step} 轮 ---")

            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=openai_tools,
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
                try:
                    arguments = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError:
                    arguments = {}
                print(f"  MCP tools/call → {name}({arguments})")

                result = mcp.call_tool(name, arguments)
                text = mcp_result_text(result)
                preview = text if len(text) <= 160 else text[:160] + "…"
                print(f"  ← {preview}")

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": text,
                    }
                )

        print(f"\n⚠️ 达到最大轮数 {MAX_ITERATIONS}，强制停止。")


if __name__ == "__main__":
    main()
