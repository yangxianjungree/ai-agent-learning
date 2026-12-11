"""Lesson 02：成本与延迟面板

跑 3 个任务，汇总每个任务的模型调用、工具调用、token 与耗时，
找出最贵的 span，并用示例单价演示成本计算。

本地 Ollama 没有真实账单；下面的单价只是演示算法，
替换成你使用的云端模型单价即可。

运行：
    uv run python 02_cost_latency.py
"""

from agent_core import run_agent
from tracing import Tracer

# 示例单价：每 1000 token 的价格（仅演示，不是真实报价）
PRICE_INPUT_PER_1K = 0.002
PRICE_OUTPUT_PER_1K = 0.006

TASKS = [
    "现在是北京时间几点？距离明天 0 点还有多少分钟？请用工具计算。",
    "混合检索里的 RRF 怎么计算？",
    "给 Agent 文件权限时应该做哪些安全措施？",
]


def main() -> None:
    records = []
    for index, task in enumerate(TASKS, 1):
        tracer = Tracer(f"lesson02-task{index}")
        answer = run_agent(task, tracer)
        record = tracer.record or {}
        records.append((task, record))
        print(f"\n任务 {index} 完成：{task}")
        print(f"  回答：{answer.strip()[:80]}")

    print("\n" + "=" * 92)
    print("成本与延迟面板")
    print("=" * 92)
    print(
        f"{'任务':<4} {'模型调用':>7} {'工具调用':>7} {'tokens':>8} "
        f"{'耗时(ms)':>10} {'示例成本':>10}"
    )
    print("-" * 92)

    total_tokens = total_ms = 0.0
    total_cost = 0.0
    for index, (_, record) in enumerate(records, 1):
        totals = record["totals"]
        cost = (
            totals["prompt_tokens"] / 1000 * PRICE_INPUT_PER_1K
            + totals["completion_tokens"] / 1000 * PRICE_OUTPUT_PER_1K
        )
        total_tokens += totals["total_tokens"]
        total_ms += record["total_ms"]
        total_cost += cost
        print(
            f"{index:<4} {totals['model_calls']:>7} {totals['tool_calls']:>7} "
            f"{totals['total_tokens']:>8} {record['total_ms']:>10.0f} "
            f"{cost:>10.4f}"
        )

    print("-" * 92)
    print(
        f"{'合计':<4} {'':>7} {'':>7} {int(total_tokens):>8} "
        f"{total_ms:>10.0f} {total_cost:>10.4f}"
    )

    all_spans = [
        (span, record["name"])
        for _, record in records
        for span in record["spans"]
    ]
    slowest = max(all_spans, key=lambda item: item[0]["duration_ms"])
    print("\n最慢的 span：")
    print(
        f"  {slowest[0]['name']}  {slowest[0]['duration_ms']:.0f} ms  "
        f"（任务 {slowest[1]}）"
    )

    llm_ms = sum(
        span["duration_ms"]
        for span, _ in all_spans
        if span["name"] == "llm.call"
    )
    tool_ms = sum(
        span["duration_ms"]
        for span, _ in all_spans
        if span["name"] == "tool.call"
    )
    print(
        f"\n耗时构成：模型调用 {llm_ms:.0f} ms，工具调用 {tool_ms:.0f} ms"
    )
    print(
        "说明：\n"
        "1. 本地模型的真实费用为 0，示例单价仅演示成本计算；\n"
        "2. 延迟通常由模型调用主导，工具调用往往很便宜；\n"
        "3. 优化前先看 trace，不要凭感觉优化。"
    )


if __name__ == "__main__":
    main()
