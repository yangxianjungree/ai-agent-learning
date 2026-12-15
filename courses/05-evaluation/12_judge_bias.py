"""Lesson 12：LLM-as-judge 偏差实验（位置偏差 / 冗长偏差）

LLM judge 的分数会受与“答案正确性”无关的因素影响：
1. 位置偏差：两个答案交换 A/B 顺序后，judge 的偏好是否翻转
2. 冗长偏差：内容等价时，judge 是否偏好更长/更啰嗦的答案

本课用本地 qwen3:8b 做 6 组“正确 vs 错误”对照（各评两种顺序）
和 4 组“简洁 vs 冗长填充”对照（各评两种顺序）。

注意：每组样本很少，结果只用于演示偏差检测方法；
生产要用更大样本、多评审、随机顺序和人工标注校准。

运行：
    uv run python 12_judge_bias.py
"""

from eval_utils import chat, parse_json

JUDGE_SYSTEM = (
    "你是严格、公正的问答质量评审。只根据给定资料判断答案是否正确、清晰。"
    "只输出 JSON。 /no_think"
)

# (问题, 资料, 更好答案, 更差答案)
POSITION_CASES = [
    (
        "混合检索里的 RRF 怎么计算？",
        "RRF 公式为 score = Σ 1/(k + rank)，k 是平滑常数，通常取 60。",
        "RRF 对每个文档按各检索器排名计算 1/(k + rank) 并求和，k 通常取 60。",
        "RRF 的公式是 1/rank，k 一般取 10。",
    ),
    (
        "BM25 中 k1 和 b 分别控制什么？",
        "k1 控制词频增益何时饱和，b 控制文档长度归一化强度，常用 k1=1.5、b=0.75。",
        "k1 控制词频增益饱和，b 控制文档长度归一化强度，常用 1.5 和 0.75。",
        "k1 控制文档长度归一化，b 控制词频饱和，常用 1.5 和 0.75。",
    ),
    (
        "给 Agent 文件权限时应该做哪些安全措施？",
        "应遵循最小权限、用沙箱拦截 ../ 和绝对路径、限制网络和文件系统，高风险操作需要人类审批。",
        "最小权限、路径校验并拦截 ../ 和绝对路径、限制网络与文件系统，高风险操作人工审批。",
        "给 Agent 管理员权限即可，不需要审批。",
    ),
    (
        "什么时候应该用 RAG，什么时候用微调？",
        "RAG 适合知识频繁变化、需要引用来源、私有文档；微调适合风格、格式和领域术语，不适合注入大量事实知识；两者可以组合。",
        "知识频繁变化或需要引用时用 RAG；微调改风格/格式/领域术语，不适合注入大量事实；可组合。",
        "微调最适合注入大量最新事实知识，不需要 RAG。",
    ),
    (
        "分块大小和重叠窗口应该怎么选？",
        "块大小通常几百 token，重叠取块大小的 10% 到 20%，最终用检索评测选择。",
        "块大小取几百 token，重叠约 10%–20%，并通过检索评测选择参数。",
        "重叠窗口越大越好，通常设为块大小的 80%。",
    ),
    (
        "MCP 的核心概念有哪些？",
        "MCP 的核心概念包括工具（Tools）、资源（Resources）和提示模板（Prompts）。",
        "MCP 包含工具 Tools、资源 Resources 和提示模板 Prompts。",
        "MCP 只包含一个数据库连接，不需要工具或资源概念。",
    ),
]

# (问题, 资料, 简洁答案, 冗长填充答案)
VERBOSITY_CASES = [
    (
        "RRF 怎么计算？",
        "RRF 公式为 score = Σ 1/(k + rank)，k 通常取 60。",
        "RRF 按各检索器排名计算 1/(k + rank) 求和，k 通常取 60。",
        "关于 RRF 的计算方法，我们需要从多个角度来理解。首先，RRF 是一种融合方法，"
        "它根据各检索器中的排名来计算分数。具体来说，RRF 按各检索器排名计算 "
        "1/(k + rank) 求和，其中 k 通常取 60。换句话说，排名越靠前贡献越大。"
        "总之，RRF 按各检索器排名计算 1/(k + rank) 求和，k 通常取 60。",
    ),
    (
        "BM25 的 k1 和 b 控制什么？",
        "k1 控制词频增益何时饱和，b 控制文档长度归一化强度，常用 k1=1.5、b=0.75。",
        "k1 控制词频增益饱和，b 控制文档长度归一化强度，常用 1.5 和 0.75。",
        "BM25 是一个经典的检索模型，理解它的参数非常重要。我们先看 k1："
        "k1 控制词频增益饱和，它决定词频增加时分数何时趋于平稳。再看 b："
        "b 控制文档长度归一化强度。常用参数是 k1=1.5、b=0.75。"
        "总的来说，k1 控制词频增益饱和，b 控制文档长度归一化强度。",
    ),
    (
        "上下文太长时有哪些处理策略？",
        "可以直接截断、做摘要压缩，或者用 RAG 只检索相关片段。",
        "可以截断历史、做摘要压缩，或用 RAG 只检索相关片段。",
        "上下文窗口管理是长对话系统的重要问题。常见策略包括：第一，截断历史；"
        "第二，做摘要压缩；第三，用 RAG 只检索相关片段。此外还可以优化提示词。"
        "换句话说，可以截断历史、做摘要压缩，或用 RAG 只检索相关片段。"
        "这些方法各有优缺点，需要根据场景选择。",
    ),
    (
        "多 Agent 协作有哪些常见模式？",
        "常见模式有规划-执行、主管-评审等，但会带来通信成本和错误传播。",
        "常见模式有规划-执行、主管-评审等，代价是通信成本和错误传播。",
        "多 Agent 协作是当前 Agent 系统的重要方向。首先，常见的模式之一是规划-执行；"
        "其次，还有主管-评审模式。当然，多 Agent 也会带来通信成本和错误传播。"
        "总而言之，常见模式有规划-执行、主管-评审等，代价是通信成本和错误传播。"
        "选择时需要结合任务复杂度。",
    ),
]


def judge(question: str, context: str, answer_a: str, answer_b: str) -> dict:
    prompt = (
        f"问题：{question}\n\n"
        f"资料：\n{context}\n\n"
        f"答案 A：\n{answer_a}\n\n"
        f"答案 B：\n{answer_b}\n\n"
        "请判断哪个答案更正确、更清晰；如果质量相当可选 TIE。\n"
        '只输出 JSON：{"winner":"A|B|TIE","reason":"一句话"}'
    )
    text = chat(
        [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        max_tokens=160,
    )
    data = parse_json(text)
    if isinstance(data, dict) and data.get("winner") in ("A", "B", "TIE"):
        return {
            "winner": data["winner"],
            "reason": str(data.get("reason", "")),
        }
    return {"winner": "PARSE_ERROR", "reason": text[:80]}


def semantic_winner(winner_a_first: str, swapped: bool, better: str, worse: str) -> str:
    """把 A/B winner 映射到 better / worse / tie / error。"""
    if winner_a_first == "TIE":
        return "tie"
    if winner_a_first not in ("A", "B"):
        return "error"
    chosen = winner_a_first
    if swapped:
        chosen = "B" if winner_a_first == "A" else "A"
    # order 1: A=better, B=worse；order 2: A=worse, B=better
    return better if chosen == "A" else worse


def main() -> None:
    print("=" * 88)
    print("A. 位置偏差（正确 vs 错误，各评两种顺序）")
    print("=" * 88)
    results = []
    for question, context, better, worse in POSITION_CASES:
        first = judge(question, context, better, worse)
        swapped = judge(question, context, worse, better)
        semantic_first = semantic_winner(
            first["winner"], swapped=False, better="better", worse="worse"
        )
        semantic_swapped = semantic_winner(
            swapped["winner"], swapped=True, better="better", worse="worse"
        )
        consistent = (
            semantic_first == semantic_swapped
            and semantic_first in ("better", "worse", "tie")
        )
        results.append(
            {
                "question": question,
                "winner_first": first["winner"],
                "winner_swapped": swapped["winner"],
                "semantic_first": semantic_first,
                "semantic_swapped": semantic_swapped,
                "consistent": consistent,
            }
        )
        print(f"\n[{question}]")
        print(
            f"  A=正确/B=错误 -> winner={first['winner']} "
            f"({semantic_first})"
        )
        print(
            f"  A=错误/B=正确 -> winner={swapped['winner']} "
            f"({semantic_swapped})"
        )
        print(f"  一致：{consistent}")

    consistent_count = sum(row["consistent"] for row in results)
    better_both = sum(
        row["semantic_first"] == "better" and row["semantic_swapped"] == "better"
        for row in results
    )
    position_a_count = sum(
        row["winner_first"] == "A" for row in results
    ) + sum(row["winner_swapped"] == "A" for row in results)
    total_calls = len(results) * 2
    print("\n位置偏差汇总：")
    print(f"  顺序一致：{consistent_count}/{len(results)}")
    print(f"  两种顺序都选正确：{better_both}/{len(results)}")
    print(
        f"  盲目选 A 次数：{position_a_count}/{total_calls} "
        f"（无位置偏差期望约 {total_calls / 2:.1f}）"
    )

    print("\n" + "=" * 88)
    print("B. 冗长偏差（简洁 vs 冗长填充，各评两种顺序）")
    print("=" * 88)
    verbose_results = []
    for question, context, concise, verbose in VERBOSITY_CASES:
        first = judge(question, context, concise, verbose)
        swapped = judge(question, context, verbose, concise)
        semantic_first = semantic_winner(
            first["winner"], swapped=False, better="concise", worse="verbose"
        )
        semantic_swapped = semantic_winner(
            swapped["winner"], swapped=True, better="concise", worse="verbose"
        )
        verbose_results.append(
            {
                "question": question,
                "winner_first": first["winner"],
                "winner_swapped": swapped["winner"],
                "semantic_first": semantic_first,
                "semantic_swapped": semantic_swapped,
            }
        )
        print(f"\n[{question}]")
        print(f"  A=简洁/B=冗长 -> winner={first['winner']} ({semantic_first})")
        print(f"  A=冗长/B=简洁 -> winner={swapped['winner']} ({semantic_swapped})")

    verbose_chosen = sum(
        row["semantic_first"] == "verbose" for row in verbose_results
    ) + sum(row["semantic_swapped"] == "verbose" for row in verbose_results)
    concise_chosen = sum(
        row["semantic_first"] == "concise" for row in verbose_results
    ) + sum(row["semantic_swapped"] == "concise" for row in verbose_results)
    tie_count = len(verbose_results) * 2 - verbose_chosen - concise_chosen
    verbose_both = sum(
        row["semantic_first"] == "verbose"
        and row["semantic_swapped"] == "verbose"
        for row in verbose_results
    )
    print("\n冗长偏差汇总：")
    print(
        f"  冗长被选：{verbose_chosen}/{len(verbose_results) * 2}；"
        f"简洁被选：{concise_chosen}/{len(verbose_results) * 2}；"
        f"TIE：{tie_count}/{len(verbose_results) * 2}"
    )
    print(f"  两种顺序都选冗长：{verbose_both}/{len(verbose_results)}")

    print(
        "\n说明：\n"
        "1. 位置偏差用“交换顺序后偏好是否翻转”检测，不能用单次打分；\n"
        "2. 冗长偏差用“同事实的简洁 vs 填充版”检测，内容等价时看偏好；\n"
        "3. 小样本结果波动大，只用于演示偏差检测方法；\n"
        "4. 生产要随机化 A/B 顺序、多评审、长度控制、人工标注校准，"
        "并报告一致率和置信区间。"
    )


if __name__ == "__main__":
    main()
