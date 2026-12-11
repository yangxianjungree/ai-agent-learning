"""Lesson 02：MCP 的 resources 与 prompts

tools 是「模型决定何时调用」的动作；resources 是「应用决定何时读取」的数据；
prompts 是可复用的提示模板。

本课：
1. resources/list 列出全部资源
2. 读取 corpus://index 和一篇文档
3. prompts/get 取 summarize_doc 模板
4. 把模板 + 资源正文交给模型

运行：
    uv run python 02_resources_prompts_agent.py
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from mcp_lite import MCPClient

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("LLM_API_KEY", "ollama"),
)
MODEL = os.getenv("LLM_MODEL", "qwen3:8b")

SERVER_SCRIPT = Path(__file__).parent / "mcp_server.py"
DOC = "09-hybrid-search.md"


def main() -> None:
    with MCPClient(SERVER_SCRIPT) as mcp:
        mcp.initialize()

        resources = mcp.list_resources()
        print("=" * 70)
        print(f"resources/list：共 {len(resources)} 个资源")
        for resource in resources[:6]:
            print(f"  - {resource['uri']}  {resource['name']}")
        print("  ...")

        prompts = mcp.list_prompts()
        print(f"\nprompts/list：共 {len(prompts)} 个模板")
        for prompt in prompts:
            print(f"  - {prompt['name']}  {prompt['description']}")

        index_text = mcp.read_resource("corpus://index")
        print("\nresources/read corpus://index（节选）：")
        print("\n".join(index_text.splitlines()[:5]))
        print("  ...")

        uri = f"corpus://doc/{DOC}"
        doc_text = mcp.read_resource(uri)
        print(f"\nresources/read {uri}：{len(doc_text)} 字符")
        print("  " + doc_text.splitlines()[0])

        prompt_messages = mcp.get_prompt("summarize_doc", {"doc": DOC})
        prompt_text = prompt_messages[0]["content"]["text"]
        print("\nprompts/get summarize_doc：")
        print("  " + prompt_text)

        # 资源正文由客户端读取后拼进上下文；prompt 只负责给指令模板
        user_content = (
            f"{prompt_text}\n\n"
            f"以下是资源 {uri} 的正文：\n\n{doc_text[:6000]}"
        )

        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "你是一个严谨的中文知识库助手，只依据给定资源回答。",
                },
                {"role": "user", "content": user_content},
            ],
        )

        print("\n" + "=" * 70)
        print("[基于 resource + prompt 的回答]")
        print(response.choices[0].message.content)
        print(
            "\n说明：tools 由模型触发，resources 由应用触发，prompts 提供可复用模板。"
            "真实客户端可以按需决定读取哪些资源、注入哪段提示。"
        )


if __name__ == "__main__":
    main()
