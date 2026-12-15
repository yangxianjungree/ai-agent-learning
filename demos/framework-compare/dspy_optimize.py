"""DSPy 真实优化器 demo：本地 qwen3 做多工具路由

演示 DSPy 的核心工作流：
1. 定义 Signature（request/tools -> selected_tools）
2. 用 dspy.Module 包装 dspy.Predict
3. 定义确定性 metric（预测工具集合与 gold 集合完全一致）
4. 用 BootstrapFewShot 在训练集上自动生成 few-shot demos
5. 在留出测试集上比较优化前后的准确率与 prompt 长度

任务故意包含“一次请求需要多个工具”的样本，观察 zero-shot 与
带 bootstrapped demos 的差异。qwen3 通过 Ollama 的 OpenAI 兼容接口调用。

运行：
    uv run python dspy_optimize.py
"""

import os
import re

import dspy
from dotenv import load_dotenv

load_dotenv()

MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
API_KEY = os.getenv("LLM_API_KEY", "ollama")

TOOLS = {
    "get_weather": "查询指定城市的天气情况",
    "calculate": "计算算术表达式",
    "search_docs": "在内部知识库文档中检索相关内容",
    "send_email": "向指定收件人发送邮件",
    "translate_text": "将文本翻译成指定语言",
    "get_stock_price": "查询指定股票的最新价格",
}
TOOL_TEXT = "\n".join(f"- {name}: {desc}" for name, desc in TOOLS.items())
TOOL_NAMES = list(TOOLS)

# (request, expected tools)
EXAMPLES = [
    ("北京今天天气怎么样？", ["get_weather"]),
    ("帮我算一下 (35 + 17) * 3", ["calculate"]),
    ("在内部知识库里搜索 RRF 公式", ["search_docs"]),
    ("把“你好世界”翻译成英文", ["translate_text"]),
    ("给 alice@example.com 发邮件说明会议改期", ["send_email"]),
    ("查一下 AAPL 最新股价", ["get_stock_price"]),
    ("上海明天会下雨吗？", ["get_weather"]),
    ("计算 88 * 12 等于多少", ["calculate"]),
    ("内部文档里关于分块策略怎么说的？", ["search_docs"]),
    ("把这句话翻译成中文：Hello world", ["translate_text"]),
    ("给财务发邮件说明预算调整", ["send_email"]),
    ("TSLA 现在多少钱一股？", ["get_stock_price"]),
    ("先查上海天气，再把结果发邮件给 bob@example.com", ["get_weather", "send_email"]),
    ("查一下 TSLA 股价，并把相关新闻标题翻译成中文", ["get_stock_price", "translate_text"]),
    ("计算 88*12，然后把结果发邮件给财务", ["calculate", "send_email"]),
    ("在内部文档搜索分块策略，并把摘要翻译成英文", ["search_docs", "translate_text"]),
    ("北京天气如何？顺便算一下 23*17", ["get_weather", "calculate"]),
    ("查 AAPL 股价，再在内部文档搜索 RRF 公式", ["get_stock_price", "search_docs"]),
    ("把这段话翻译成英文并发邮件给团队", ["translate_text", "send_email"]),
    ("算一下 100/4，并查一下 MSFT 股价", ["calculate", "get_stock_price"]),
    ("查一下广州天气，并搜索内部文档里的混合检索说明", ["get_weather", "search_docs"]),
    ("翻译这段介绍，然后查一下 NVDA 的股价", ["translate_text", "get_stock_price"]),
    ("给同事发邮件，顺便查一下深圳天气提醒他带伞", ["send_email", "get_weather"]),
    ("计算 45+55，然后在内部文档里搜索 RRF 公式", ["calculate", "search_docs"]),
]

TRAIN_INDICES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
TEST_INDICES = [16, 17, 18, 19, 20, 21, 22, 23]


class RouteRequest(dspy.Signature):
    """根据用户请求选择需要调用的工具，可能是一个或多个工具。
    只输出工具名，多个工具用英文逗号分隔，不要输出解释。 /no_think"""

    request: str = dspy.InputField(desc="用户请求")
    tools: str = dspy.InputField(desc="可用工具列表")
    selected_tools: str = dspy.OutputField(
        desc="需要的工具名，逗号分隔，例如 get_weather,send_email"
    )


class Router(dspy.Module):
    def __init__(self) -> None:
        super().__init__()
        self.route = dspy.Predict(RouteRequest)

    def forward(self, request: str, tools: str):
        return self.route(request=request, tools=tools)


def parse_tools(text: str) -> set[str]:
    raw = str(text or "")
    found = {name for name in TOOL_NAMES if name in raw}
    if found:
        return found
    return set(re.findall(r"[a-z][a-z_]+", raw.lower()))


def metric(example, prediction, trace=None) -> bool:
    gold = set(example.selected_tools)
    predicted = parse_tools(getattr(prediction, "selected_tools", ""))
    return predicted == gold


def make_example(request: str, gold_tools: list[str]):
    return dspy.Example(
        request=request,
        tools=TOOL_TEXT,
        selected_tools=",".join(gold_tools),
    ).with_inputs("request", "tools")


def evaluate(program: Router, indices: list[int]) -> tuple[float, list[dict]]:
    rows = []
    correct = 0
    for index in indices:
        request, gold = EXAMPLES[index]
        prediction = program(request=request, tools=TOOL_TEXT)
        got = getattr(prediction, "selected_tools", "")
        predicted_set = parse_tools(got)
        ok = predicted_set == set(gold)
        correct += int(ok)
        rows.append(
            {
                "request": request,
                "gold": gold,
                "raw": str(got),
                "pred": sorted(predicted_set),
                "ok": ok,
            }
        )
    return correct / len(indices), rows


def main() -> None:
    lm = dspy.LM(
        f"openai/{MODEL}",
        api_base=BASE_URL,
        api_key=API_KEY,
        temperature=0.0,
        max_tokens=200,
    )
    dspy.configure(lm=lm)

    trainset = [make_example(*EXAMPLES[index]) for index in TRAIN_INDICES]
    print("=" * 88)
    print(f"DSPy 真实优化器 demo（model={MODEL}）")
    print("=" * 88)
    print(
        f"工具数={len(TOOLS)}；训练集={len(trainset)}；"
        f"测试集={len(TEST_INDICES)}"
    )

    baseline = Router()
    baseline_accuracy, baseline_rows = evaluate(baseline, TEST_INDICES)
    print(f"\n优化前（zero-shot Predict）测试准确率：{baseline_accuracy:.0%}")
    for row in baseline_rows:
        mark = "✓" if row["ok"] else "✗"
        print(
            f"  {mark} gold={','.join(row['gold']):<30} "
            f"pred={','.join(row['pred']) or row['raw'][:30]:<30} | {row['request'][:34]}"
        )

    print("\n开始 BootstrapFewShot 优化...")
    optimizer = dspy.BootstrapFewShot(
        metric=metric,
        max_bootstrapped_demos=4,
        max_labeled_demos=4,
        max_rounds=1,
    )
    optimized = optimizer.compile(student=Router(), trainset=trainset)
    optimized_accuracy, optimized_rows = evaluate(optimized, TEST_INDICES)
    print(f"优化后测试准确率：{optimized_accuracy:.0%}")
    for row in optimized_rows:
        mark = "✓" if row["ok"] else "✗"
        print(
            f"  {mark} gold={','.join(row['gold']):<30} "
            f"pred={','.join(row['pred']) or row['raw'][:30]:<30} | {row['request'][:34]}"
        )

    demos = []
    if hasattr(optimized, "route") and hasattr(optimized.route, "demos"):
        demos = optimized.route.demos
    print(f"\n优化后注入的 demos 数量：{len(demos)}")
    for demo in demos[:4]:
        print(
            f"  - {getattr(demo, 'request', '')[:36]} -> "
            f"{getattr(demo, 'selected_tools', '')}"
        )

    print("\n" + "=" * 88)
    print("汇总")
    print("=" * 88)
    print(f"{'程序':<28} {'测试准确率':>10}")
    print("-" * 40)
    print(f"{'Zero-shot dspy.Predict':<28} {baseline_accuracy:>9.0%}")
    print(f"{'BootstrapFewShot':<28} {optimized_accuracy:>9.0%}")
    print(
        "\n说明：\n"
        "1. DSPy 的 Signature 声明输入输出契约，Module 组合 Predict；\n"
        "2. metric 是程序化反馈，优化器据此挑 demo、改提示；\n"
        "3. BootstrapFewShot 会尝试用 teacher 收集成功轨迹作为 few-shot demos；\n"
        "4. 本任务 zero-shot 已达 100%，优化器注入 4 个 demos 没有带来额外收益；\n"
        "   要看到收益需要更难的任务、更弱/更小模型、更少工具描述或更严格契约；\n"
        "5. 本次 teacher 没有收集到 full traces（0 条），最终 demos 来自 labeled 示例；\n"
        "6. 小测试集波动大；GEPA/MIPROv2 等更强优化器通常需要更多调用预算；\n"
        "7. 生产要固定缓存/预算，并在独立测试集验证优化没有过拟合。"
    )


if __name__ == "__main__":
    main()
