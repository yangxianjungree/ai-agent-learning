"""Lesson 01：结构化追踪

跑一次真实 Agent（时间 + 计算器 + 检索工具），
把每个模型调用、工具调用记录成 span，并输出耗时与 token。

Trace 持久化到 logs/traces.jsonl，一行一条任务记录。

运行：
    uv run python 01_tracing.py
"""

from agent_core import run_agent
from tracing import TRACE_LOG, Tracer, print_spans

QUESTION = (
    "现在是北京时间几点？"
    "用 calculate 算一下从此刻到明天 0 点还有多少分钟；"
    "再检索一下 RRF 的公式。"
)


def main() -> None:
    tracer = Tracer("lesson01-tracing")

    print("=" * 78)
    print("问题：", QUESTION)
    print("=" * 78)

    answer = run_agent(QUESTION, tracer)
    record = tracer.record or {}

    print("\n[最终回答]")
    print(answer)

    print("\n[Span 明细]")
    print_spans(tracer)

    totals = tracer.totals()
    print("\n" + "=" * 78)
    print("Trace 汇总")
    print("=" * 78)
    print(f"  trace_id      : {tracer.trace_id}")
    print(f"  总耗时        : {record.get('total_ms', 0):.1f} ms")
    print(f"  模型调用      : {totals['model_calls']}")
    print(f"  工具调用      : {totals['tool_calls']}")
    print(
        f"  tokens        : {totals['total_tokens']} "
        f"(prompt={totals['prompt_tokens']}, completion={totals['completion_tokens']})"
    )
    print(f"  错误 span     : {totals['errors']}")
    print(f"  trace 文件    : {TRACE_LOG}")
    print(
        "\n说明：trace 把一次任务拆成可观测的 span；"
        "生产里通常接 OpenTelemetry/后端，这里用 JSONL 演示同样的数据。"
    )


if __name__ == "__main__":
    main()
