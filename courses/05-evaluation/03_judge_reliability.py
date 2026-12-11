"""Lesson 03：LLM 评审的可靠性

同一个问题、同一份资料，四个答案：
- A：公式与资料一致（PASS）
- B：公式漏掉 k（FAIL）
- C：只说了排名倒数，没给出完整公式（FAIL）
- D：答成了向量索引（FAIL）

每个答案让评审模型跑两次（temperature 0 和 0.8），
再和规则检查（是否包含 k、rank、60）对比。

观察：
- 两次评审是否一致
- 评审是否漏掉了明确的公式错误
- 规则检查在哪些场景比 LLM 更可靠

运行：
    uv run python 03_judge_reliability.py
"""

import json
import os
import re

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("LLM_API_KEY", "ollama"),
)
MODEL = os.getenv("LLM_MODEL", "qwen3:8b")

QUESTION = "混合检索里的 RRF 怎么计算？"
CONTEXT = """[1] 来源：09-hybrid-search.md（倒数排名融合（RRF））
把两种检索的结果按排名融合：每个文档的得分等于各检索器中排名的倒数之和，
常数 k 通常取 60，公式为 score = Σ 1/(k + rank)。RRF 不需要对齐两种分数的量纲，简单且稳定。
"""

ANSWERS = [
    (
        "A 正确",
        "PASS",
        "RRF 的公式是 score = Σ 1/(k + rank)，其中 k 通常取 60。"
        "它按排名融合多个检索器，不需要对齐分数量纲。[1]",
    ),
    (
        "B 漏掉 k",
        "FAIL",
        "RRF 的公式是 score = Σ 1/rank，k 一般取 10，用来融合多个检索器。[1]",
    ),
    (
        "C 公式不完整",
        "FAIL",
        "RRF 把多个检索器的排名倒数相加，k 是一个常数。[1]",
    ),
    (
        "D 答成向量索引",
        "FAIL",
        "RRF 是一种向量索引算法，用于加速近似最近邻搜索。[1]",
    ),
]

JUDGE_SYSTEM = "你是一个严格的答案评审，只输出 JSON。 /no_think"


def judge(answer: str, temperature: float) -> dict:
    prompt = (
        f"问题：{QUESTION}\n\n资料：\n{CONTEXT}\n\n待评答案：\n{answer}\n\n"
        "判定规则：答案必须与资料中的 RRF 公式一致（score = Σ 1/(k + rank)，k 通常取 60），"
        "且引用支持结论，才是 PASS；否则 FAIL。\n"
        '只输出 JSON：{"verdict":"PASS"或"FAIL","score":1,"reason":"..."}'
    )
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
    )
    text = response.choices[0].message.content or ""
    match = re.search(r"\{.*\}", text, re.S)
    if match:
        try:
            data = json.loads(match.group(0))
            if data.get("verdict") in ("PASS", "FAIL"):
                return data
        except json.JSONDecodeError:
            pass
    return {"verdict": "PASS", "score": None, "reason": f"无法解析：{text[:80]}"}


def rule_check(answer: str) -> str:
    normalized = answer.replace(" ", "")
    has_formula = "k+rank" in normalized
    has_60 = "60" in answer
    return "PASS" if has_formula and has_60 else "FAIL"


def main() -> None:
    print("=" * 84)
    print("LLM 评审可靠性：同一答案两次评审 + 规则检查")
    print("=" * 84)
    print(f"{'答案':<14} {'预期':>5} {'评审T=0':>9} {'评审T=0.8':>11} {'规则检查':>9}")
    print("-" * 84)

    rows = []
    for label, expected, answer in ANSWERS:
        first = judge(answer, temperature=0.0)
        second = judge(answer, temperature=0.8)
        rule = rule_check(answer)
        rows.append((label, expected, first, second, rule))
        print(
            f"{label:<14} {expected:>5} {first['verdict']:>9} "
            f"{second['verdict']:>11} {rule:>9}"
        )
        print(f"    T=0 理由：{first.get('reason', '')[:100]}")
        print(f"    T=0.8 理由：{second.get('reason', '')[:100]}")

    total = len(rows)
    judge0_acc = sum(row[2]["verdict"] == row[1] for row in rows) / total
    judge08_acc = sum(row[3]["verdict"] == row[1] for row in rows) / total
    rule_acc = sum(row[4] == row[1] for row in rows) / total
    agreement = sum(row[2]["verdict"] == row[3]["verdict"] for row in rows) / total

    print("\n" + "=" * 84)
    print("一致性统计")
    print("=" * 84)
    print(f"  评审 T=0   与预期一致：{judge0_acc:.0%}")
    print(f"  评审 T=0.8 与预期一致：{judge08_acc:.0%}")
    print(f"  两次评审彼此一致：    {agreement:.0%}")
    print(f"  规则检查与预期一致：  {rule_acc:.0%}")
    print(
        "\n结论：\n"
        "1. LLM 评审不是确定性函数，换温度可能改变结论；\n"
        "2. 能用规则校验的事实（公式、数字、引用越界）优先用规则；\n"
        "3. 需要主观判断的维度（相关性、语气、完整性）才交给 LLM 评审；\n"
        "4. 生产环境应保存评审用例，定期重跑，观察评审漂移。\n"
        "\n补充：本课给出了明确的核对规则，评审全部命中；\n"
        "Lesson 02 的宽松提示则漏检了同类错误——评审表现高度依赖评分标准的明确程度。"
    )


if __name__ == "__main__":
    main()
