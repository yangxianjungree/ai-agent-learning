"""Demo 04：上下文管理 —— 截断 vs 摘要

Agent 每一轮都要把完整对话历史重新发给模型：
- 历史越长，prompt tokens 越多，成本和延迟越高
- 最终会撞上上下文窗口上限

两种常见策略：
A. 截断（滑动窗口）：只保留最近 N 条消息——简单、便宜，但会"忘事"
B. 摘要压缩：把较早的消息交给模型总结，替换成一条摘要——保留关键事实

本 demo 用同一个对话分别演示两种策略，观察模型还能不能记住早期信息。

注：Qwen3 默认开启 thinking，本 demo 在系统提示里加 /no_think 提速。

运行：
    uv run python 04_context_memory.py
"""

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("LLM_API_KEY", "ollama"),
)
MODEL = os.getenv("LLM_MODEL", "qwen3:8b")

# /no_think 是 Qwen3 的开关，告诉模型不要输出思考过程
SYSTEM = "你是一个简洁的中文助手，回答尽量短。 /no_think"


def chat(messages: list[dict], label: str) -> tuple[str, int]:
    """发一次请求，返回 (回答, prompt_tokens)。"""
    response = client.chat.completions.create(model=MODEL, messages=messages)
    usage = response.usage
    prompt_tokens = usage.prompt_tokens if usage else -1
    completion_tokens = usage.completion_tokens if usage else -1
    print(f"    [{label}] prompt={prompt_tokens} completion={completion_tokens}")
    return (response.choices[0].message.content or ""), prompt_tokens


def truncate_history(messages: list[dict], keep_last: int = 2) -> list[dict]:
    """策略 A：保留 system + 最近 keep_last 条消息。"""
    return [messages[0]] + messages[-keep_last:]


def summarize_history(messages: list[dict], keep_last: int = 2) -> list[dict]:
    """策略 B：把较早的消息压缩成摘要，拼进 system 提示。

    真正实现时通常会按 token 阈值触发（例如超过窗口 70%），
    这里为了演示直接调用一次。
    """
    old = messages[1:-keep_last]
    transcript = "\n".join(f"{m['role']}: {m['content']}" for m in old)

    summary_messages = [
        {
            "role": "system",
            "content": (
                "你在压缩对话历史。把下面的内容整理成简短摘要，"
                "保留所有关键事实（名字、喜好、地点等），不要遗漏。 /no_think"
            ),
        },
        {"role": "user", "content": transcript},
    ]
    summary, _ = chat(summary_messages, "生成摘要")
    print(f"    摘要内容：{summary.strip()}")

    merged_system = (
        messages[0]["content"]
        + "\n\n以下是早期对话的摘要：\n"
        + summary
    )
    return [{"role": "system", "content": merged_system}] + messages[-keep_last:]


def main() -> None:
    # 阶段 1：正常对话，早期埋一个"事实"
    messages = [{"role": "system", "content": SYSTEM}]
    turns = [
        "请记住：我叫 Stephen，我最喜欢的颜色是蓝色。",
        "今天我在学习 AI Agent 开发。",
        "我住在杭州。",
    ]

    print("=" * 60)
    print("阶段 1：正常对话（观察 prompt tokens 逐轮增长）")
    print("=" * 60)

    for i, text in enumerate(turns, 1):
        messages.append({"role": "user", "content": text})
        reply, _ = chat(messages, f"第 {i} 轮")
        messages.append({"role": "assistant", "content": reply})
        print(f"    助手：{reply.strip()[:60]}")

    question = "我叫什么名字？我最喜欢的颜色是什么？"

    print("\n" + "=" * 60)
    print("阶段 2A：直接截断，只保留最近 2 条（早期的名字和颜色被丢掉了）")
    print("=" * 60)
    truncated = truncate_history(messages, keep_last=2)
    truncated.append({"role": "user", "content": question})
    reply_a, tokens_a = chat(truncated, "截断后回答")
    print(f"    回答：{reply_a.strip()}")

    print("\n" + "=" * 60)
    print("阶段 2B：摘要压缩，早期对话被总结进 system 提示")
    print("=" * 60)
    compacted = summarize_history(messages, keep_last=2)
    compacted.append({"role": "user", "content": question})
    reply_b, tokens_b = chat(compacted, "摘要后回答")
    print(f"    回答：{reply_b.strip()}")

    print("\n" + "=" * 60)
    print("对比")
    print("=" * 60)
    print(f"  截断策略 prompt tokens：{tokens_a}")
    print(f"  摘要策略 prompt tokens：{tokens_b}")
    print("  截断便宜但会忘事；摘要多花一次调用，但保住了关键事实。")


if __name__ == "__main__":
    main()
