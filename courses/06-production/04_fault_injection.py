"""Lesson 04：故障注入

生产系统必须假设故障会发生：
1. 模型给出非法 JSON 参数
2. 工具超时/抛异常
3. 上下文超出预算

本课用脚本化故障演示三种降级策略，并把错误记录进 trace。
不调用真实模型，结果稳定、可重复。

运行：
    uv run python 04_fault_injection.py
"""

from agent_core import execute_tool
from tracing import Tracer, print_spans

MAX_CONTEXT_CHARS = 1200


def fault_invalid_json(tracer: Tracer) -> None:
    print("\n[故障 1] 模型给出非法 JSON 参数")
    result = execute_tool("calculate", "{not-valid-json", tracer)
    print("  宿主回传给模型的工具结果：")
    print("   ", result)


def fault_tool_timeout(tracer: Tracer) -> None:
    print("\n[故障 2] 工具超时")
    try:
        with tracer.span("tool.call", tool="slow_tool") as span:
            span["attrs"]["timeout_s"] = 5
            raise TimeoutError("模拟超时：工具 5 秒未返回")
    except TimeoutError as exc:
        print("  捕获到：", exc)
        print(
            "  降级策略：把错误文本作为 role=tool 的结果回传给模型，"
            "由模型决定重试、换工具还是向用户说明。"
        )


def enforce_context_budget(
    messages: list[dict],
    tracer: Tracer,
    max_chars: int = MAX_CONTEXT_CHARS,
) -> list[dict]:
    total = sum(len(str(message.get("content", ""))) for message in messages)
    if total <= max_chars:
        return messages

    kept = [messages[0]] + messages[-2:]
    dropped = len(messages) - len(kept)
    with tracer.span(
        "context.truncate",
        total_chars=total,
        max_chars=max_chars,
    ) as span:
        span["attrs"]["dropped_messages"] = dropped
    return kept


def fault_context_overflow(tracer: Tracer) -> None:
    print("\n[故障 3] 上下文超出预算")
    messages = [
        {"role": "system", "content": "你是助手"},
        {"role": "user", "content": "很长的历史消息。" * 200},
        {"role": "assistant", "content": "很长的历史回答。" * 200},
        {"role": "user", "content": "另一个很长的问题。" * 200},
        {"role": "user", "content": "当前问题：RRF 怎么算？"},
    ]
    kept = enforce_context_budget(messages, tracer)
    print(f"  原始消息数：{len(messages)}，保留：{len(kept)}")
    print(
        "  降级策略：截断 + 保留 system 和最近消息；"
        "更成熟的做法是摘要压缩或外置到检索。"
    )


def main() -> None:
    tracer = Tracer("lesson04-fault-injection")

    print("=" * 78)
    print("故障注入与降级策略")
    print("=" * 78)

    fault_invalid_json(tracer)
    fault_tool_timeout(tracer)
    fault_context_overflow(tracer)

    tracer.finish("fault injection demo")

    print("\n" + "=" * 78)
    print("Trace：错误 span 也被记录")
    print("=" * 78)
    print_spans(tracer)

    totals = tracer.totals()
    print(f"\n错误 span 数：{totals['errors']}")
    print(
        "\n生产原则：\n"
        "1. 所有外部调用都要有超时；\n"
        "2. 模型输出必须校验（JSON、Schema、引用编号）；\n"
        "3. 工具错误要回传给模型，不要静默吞掉；\n"
        "4. 上下文要有预算，超限时截断/摘要/外置；\n"
        "5. 故障要进 trace，才能复盘。"
    )


if __name__ == "__main__":
    main()
