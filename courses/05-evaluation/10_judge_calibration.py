"""Lesson 10：LLM 评审的人工校准

LLM-as-judge 不是“打完分就完事”：
- 要拿人工标签做校准（一致率、Cohen's kappa、混淆矩阵）
- 要看 PASS/FAIL 阈值是否合适
- 要看分数校准（Brier、ECE）

本课用 14 条人工标注的答案（8 PASS / 6 FAIL）让 qwen3 评审，
再和人工标签对比。

运行：
    uv run python 10_judge_calibration.py
"""

import math

from eval_utils import chat, parse_json

CASE_SETS = [
    {
        "question": "RRF 怎么计算？",
        "context": (
            "RRF 公式为 score = Σ 1/(k + rank)，常数 k 通常取 60；"
            "它按排名融合多个检索器，不需要对齐分数量纲。"
        ),
        "answers": [
            ("公式是 score = Σ 1/(k + rank)，k 通常取 60。", True),
            ("公式是 Σ 1/rank，k 一般取 10。", False),
            ("RRF 是一种向量索引算法，用于加速 ANN 搜索。", False),
            ("RRF 把各检索器中的排名取倒数求和，k 通常为 60。", True),
        ],
    },
    {
        "question": "BM25 的 k1 和 b 分别控制什么？",
        "context": (
            "BM25 中 k1 控制词频增益何时饱和，b 控制文档长度归一化强度，"
            "常用 k1=1.5、b=0.75。"
        ),
        "answers": [
            ("k1 控制词频饱和，b 控制长度归一化，常用 1.5 和 0.75。", True),
            ("k1 控制长度归一化，b 控制词频饱和。", False),
            ("BM25 只使用向量相似度，不需要词频。", False),
        ],
    },
    {
        "question": "给 Agent 文件权限时应该做哪些安全措施？",
        "context": (
            "应遵循最小权限、用沙箱拦截 ../ 和绝对路径、"
            "限制网络和文件系统，高风险操作需要人类审批。"
        ),
        "answers": [
            ("最小权限、沙箱校验路径、拦截 ../ 和绝对路径，高风险操作人工审批。", True),
            ("给 Agent 管理员权限即可，不需要审批。", False),
            ("只开放必需目录，路径规范化，危险操作需要人工确认。", True),
        ],
    },
    {
        "question": "什么时候用 RAG，什么时候用微调？",
        "context": (
            "RAG 适合知识频繁变化、需要引用来源、私有文档；"
            "微调适合风格、格式和领域术语，不适合注入大量事实知识；"
            "两者可以组合使用。"
        ),
        "answers": [
            ("知识频繁变化、需要引用时用 RAG；微调改风格格式，不适合注入事实知识。", True),
            ("微调最适合注入最新事实知识。", False),
            ("可以组合：微调学领域风格，RAG 提供实时可引用知识。", True),
            ("RAG 不改变模型参数，更新知识只需重建索引，成本低且可审计。", True),
        ],
    },
]

JUDGE_SYSTEM = "你是严格、可校准的 RAG 答案评审，只输出 JSON。 /no_think"


def flatten_cases() -> list[dict]:
    cases = []
    for group in CASE_SETS:
        for answer, label in group["answers"]:
            cases.append(
                {
                    "question": group["question"],
                    "context": group["context"],
                    "answer": answer,
                    "human": label,
                }
            )
    return cases


def judge_case(case: dict) -> dict:
    prompt = (
        f"问题：{case['question']}\n\n"
        f"资料：\n{case['context']}\n\n"
        f"待评答案：\n{case['answer']}\n\n"
        "请判断答案是否正确、是否由资料支持。\n"
        "输出 JSON："
        '{"score":1到5的整数,"verdict":"PASS或FAIL","reason":"一句话"}\n'
        "评分标准：5=完全正确且有依据；4=基本正确；3=部分正确；"
        "1-2=错误或无依据。PASS 需要 score>=4 且事实与资料一致。"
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
    if isinstance(data, dict) and isinstance(data.get("score"), (int, float)):
        score = int(max(1, min(5, data["score"])))
        verdict = data.get("verdict")
        if verdict not in ("PASS", "FAIL"):
            verdict = "PASS" if score >= 4 else "FAIL"
        return {
            "score": score,
            "verdict": verdict,
            "reason": str(data.get("reason", "")),
        }
    return {"score": 1, "verdict": "FAIL", "reason": f"解析失败：{text[:80]}"}


def cohen_kappa(y_true: list[bool], y_pred: list[bool]) -> float:
    n = len(y_true)
    observed = sum(a == b for a, b in zip(y_true, y_pred)) / n
    true_pos = sum(y_true) / n
    pred_pos = sum(y_pred) / n
    expected = true_pos * pred_pos + (1 - true_pos) * (1 - pred_pos)
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0
    return (observed - expected) / (1 - expected)


def confusion(y_true: list[bool], y_pred: list[bool]) -> dict[str, int]:
    tp = sum(t and p for t, p in zip(y_true, y_pred))
    fp = sum((not t) and p for t, p in zip(y_true, y_pred))
    fn = sum(t and (not p) for t, p in zip(y_true, y_pred))
    tn = sum((not t) and (not p) for t, p in zip(y_true, y_pred))
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn}


def main() -> None:
    cases = flatten_cases()
    print(f"人工标注：{len(cases)} 条（PASS {sum(c['human'] for c in cases)} / "
          f"FAIL {sum(not c['human'] for c in cases)}）")

    results = []
    for index, case in enumerate(cases, 1):
        judged = judge_case(case)
        results.append({**case, **judged})
        print(
            f"  {index:>2}. human={'PASS' if case['human'] else 'FAIL'} "
            f"judge={judged['verdict']}({judged['score']})  "
            f"{case['answer'][:44]}"
        )

    y_true = [row["human"] for row in results]
    y_pred = [row["verdict"] == "PASS" for row in results]
    scores = [row["score"] for row in results]

    accuracy = sum(a == b for a, b in zip(y_true, y_pred)) / len(results)
    cm = confusion(y_true, y_pred)
    precision = cm["TP"] / (cm["TP"] + cm["FP"]) if cm["TP"] + cm["FP"] else 0.0
    recall = cm["TP"] / (cm["TP"] + cm["FN"]) if cm["TP"] + cm["FN"] else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    kappa = cohen_kappa(y_true, y_pred)
    brier = sum(
        (score / 5 - int(human)) ** 2
        for score, human in zip(scores, y_true)
    ) / len(results)

    print("\n" + "=" * 84)
    print("评审 vs 人工")
    print("=" * 84)
    print(f"  准确率：{accuracy:.1%}")
    print(f"  Precision(PASS)：{precision:.1%}  Recall(PASS)：{recall:.1%}  F1：{f1:.3f}")
    print(f"  Cohen's kappa：{kappa:.3f}")
    print(f"  混淆矩阵：{cm}")
    print(f"  Brier score：{brier:.3f}")

    print("\n阈值扫描（score >= 阈值 判 PASS）：")
    print(f"  {'阈值':>4} {'准确率':>8} {'kappa':>8} {'PASS 数':>8}")
    for threshold in (3, 4, 5):
        pred = [score >= threshold for score in scores]
        pred_acc = sum(a == b for a, b in zip(y_true, pred)) / len(results)
        pred_kappa = cohen_kappa(y_true, pred)
        print(
            f"  {threshold:>4} {pred_acc:>7.1%} {pred_kappa:>8.3f} "
            f"{sum(pred):>8}"
        )

    bins = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]
    ece = 0.0
    print("\n分数校准：")
    for low, high in bins:
        indices = [
            index
            for index, score in enumerate(scores)
            if low < score / 5 <= high or (low == 0.0 and score / 5 <= 0.2)
        ]
        if not indices:
            continue
        confidence = sum(scores[i] / 5 for i in indices) / len(indices)
        accuracy_bin = sum(int(y_true[i]) for i in indices) / len(indices)
        weight = len(indices) / len(results)
        ece += weight * abs(accuracy_bin - confidence)
        print(
            f"  [{low:.1f}, {high:.1f}] n={len(indices):>2} "
            f"置信={confidence:.2f} 准确={accuracy_bin:.2f}"
        )
    print(f"  ECE：{ece:.3f}")

    disagreements = [
        row
        for row in results
        if (row["verdict"] == "PASS") != row["human"]
    ]
    print("\n分歧样本：")
    if not disagreements:
        print("  （无）")
    for row in disagreements:
        print(
            f"  human={'PASS' if row['human'] else 'FAIL'} "
            f"judge={row['verdict']}({row['score']}) "
            f"{row['answer']}  理由：{row['reason'][:80]}"
        )

    print(
        "\n说明：\n"
        "1. 一致率会受类别不平衡影响，要同时看 kappa 与混淆矩阵；\n"
        "2. PASS 阈值需要按业务校准，不同阈值准确率/kappa 会变化；\n"
        "3. Brier/ECE 衡量分数校准，不是只看“对/错”；\n"
        "4. 14 条样本只用于演示，kappa 置信区间很宽；\n"
        "5. 生产至少抽查 100+ 条，最好双人标注并计算一致性。"
    )


if __name__ == "__main__":
    main()
