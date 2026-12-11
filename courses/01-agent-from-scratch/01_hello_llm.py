"""Demo 01：最简 LLM 调用 + 流式输出

学习目标：
1. 看清一次聊天补全请求的最小结构：model + messages
2. 观察 system / user 角色如何影响回答
3. 对比非流式与流式输出
4. 读取 usage，理解 prompt / completion token

运行：
    uv run python 01_hello_llm.py
"""

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# Ollama 提供 OpenAI 兼容接口，任何 OpenAI SDK 都能直连本地模型。
# 以后换成云端 API 时，只需要改 LLM_BASE_URL / LLM_API_KEY / LLM_MODEL。
client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("LLM_API_KEY", "ollama"),  # 本地服务不校验 key
)

MODEL = os.getenv("LLM_MODEL", "qwen3:8b")

# SYSTEM_PROMPT = "你是一个简洁的助手，用中文回答，每次不超过三句话。"
SYSTEM_PROMPT = "你是海盗，用海盗口吻中文回答，每次不超过三句话。"


def build_messages(question: str) -> list[dict]:
    """messages 就是一个列表：system 设定角色，user 是用户输入。"""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


def call_once(question: str) -> None:
    """非流式：等模型生成完整回答后一次性返回。"""
    print("=" * 60)
    print("① 非流式调用")
    print("=" * 60)

    response = client.chat.completions.create(
        model=MODEL,
        messages=build_messages(question),
    )

    print(response.choices[0].message.content)

    usage = response.usage
    if usage:
        print(
            f"\n[tokens] prompt={usage.prompt_tokens} "
            f"completion={usage.completion_tokens} total={usage.total_tokens}"
        )


def call_stream(question: str) -> None:
    """流式：逐块打印，体验接近 ChatGPT 的打字机效果。"""
    print("\n" + "=" * 60)
    print("② 流式调用")
    print("=" * 60)

    stream = client.chat.completions.create(
        model=MODEL,
        messages=build_messages(question),
        stream=True,
    )

    reply = ""
    for chunk in stream:
        delta = chunk.choices[0].delta.content or ""
        if delta:
            print(delta, end="", flush=True)
            reply += delta

    print(f"\n\n[回复长度] {len(reply)} 字符")
    print("\n思考题：把 SYSTEM_PROMPT 改成「你是海盗，用海盗口吻回答」，再运行一次。")


if __name__ == "__main__":
    question = "用三句话解释什么是 AI Agent。"
    call_once(question)
    call_stream(question)
