"""Lesson 17：引用归因检查与 CoVe（Chain-of-Verification）

两部分：
A. 引用归因检查
   - “有引用”不等于“引用正确”
   - 把答案拆成句子，解析 [n] 引用，计算引用存在率、非法引用、
     以及基于词项重叠的 support（只做轻量基线，生产可用 NLI/LLM judge）
   - 覆盖：正确引用、引错文档、引用存在但无依据、完全没有引用

B. CoVe（Chain-of-Verification）
   - 给定带事实错误的草稿，比较：
     1. Direct revise：直接让模型对照资料修正（1 次 LLM 调用）
     2. CoVe：先生成核实问题 → 独立回答（不看草稿）→ 再修正
   - 比较修正正确题数与 LLM 调用次数

注意：本课只演示机制；生产要结合 NLI/人工抽检、证据 span 定位和成本预算。

运行：
    uv run python 17_attribution_cove.py
"""

import re

from course_utils import chat, parse_json
from rag_common import tokenize

SYSTEM = "你是严谨的 RAG 答案助手，只根据资料回答。 /no_think"

CONTEXTS = {
    "rrf": (
        "RRF 公式为 score = Σ 1/(k + rank)，其中 k 是平滑常数，通常取 60。"
        "它按排名融合多个检索器，不需要对齐分数量纲。"
    ),
    "bm25": (
        "BM25 中 k1 控制词频增益何时饱和，b 控制文档长度归一化强度，"
        "常用 k1=1.5、b=0.75。"
    ),
    "safety": (
        "给 Agent 文件权限时应遵循最小权限原则，只开放必需目录；"
        "对文件路径做规范化，拦截 ../ 和绝对路径；"
        "高风险操作需要人类审批。"
    ),
    "rag_ft": (
        "RAG 适合知识频繁变化、需要引用来源、私有文档；"
        "微调适合风格、格式和领域术语，不适合注入大量事实知识；"
        "两者可以组合使用。"
    ),
}

# A. 引用归因检查样本（每句带引用）
CITATION_CASES = [
    {
        "name": "正确引用",
        "chunks": [CONTEXTS["rrf"]],
        "answer": (
            "RRF 公式为 score = Σ 1/(k + rank)，k 通常取 60 [1]。"
            "RRF 按排名融合多个检索器，不需要对齐分数量纲 [1]。"
        ),
    },
    {
        "name": "引错文档",
        "chunks": [CONTEXTS["rrf"], CONTEXTS["bm25"]],
        "answer": "RRF 的平滑常数 k 通常取 60 [2]。",
    },
    {
        "name": "引用存在但无依据",
        "chunks": [CONTEXTS["rrf"]],
        "answer": "RRF 由 Google 在 2024 年首次提出 [1]。",
    },
    {
        "name": "完全没有引用",
        "chunks": [CONTEXTS["rrf"]],
        "answer": "RRF 的公式是 1/(k + rank)，k 通常取 60。",
    },
]

# B. CoVe 样本：草稿故意包含事实错误
COVE_CASES = [
    {
        "name": "RRF 参数与公式",
        "context": CONTEXTS["rrf"],
        "draft": "RRF 用 k=10，公式是 1/rank。",
        "expected": ["60", "k+rank"],
    },
    {
        "name": "BM25 参数",
        "context": CONTEXTS["bm25"],
        "draft": "BM25 中 k1 控制长度归一化，b 控制词频饱和，默认 k1=1.2、b=0.5。",
        "expected": ["饱和", "1.5", "0.75"],
    },
    {
        "name": "Agent 安全",
        "context": CONTEXTS["safety"],
        "draft": "给 Agent 管理员权限即可，高风险操作不需要审批。",
        "expected": ["最小权限", "审批"],
    },
    {
        "name": "RAG vs 微调",
        "context": CONTEXTS["rag_ft"],
        "draft": "微调最适合注入大量最新事实知识，不需要 RAG。",
        "expected": ["不适合", "rag"],
    },
]

CITATION_PATTERN = re.compile(r"\[(\d+)\]")
SUPPORT_THRESHOLD = 0.3


def normalize(text: str) -> str:
    return "".join(text.replace(" ", "").lower().split())


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[。！？!?])", text)
    return [part.strip() for part in parts if part.strip()]


def lexical_support(sentence: str, chunk_text: str) -> float:
    clean_sentence = CITATION_PATTERN.sub("", sentence)
    sentence_tokens = set(tokenize(clean_sentence))
    chunk_tokens = set(tokenize(chunk_text))
    if not sentence_tokens:
        return 0.0
    return len(sentence_tokens & chunk_tokens) / len(sentence_tokens)


def evaluate_citation_case(case: dict, threshold: float) -> dict:
    total = 0
    with_citation = 0
    invalid = 0
    supported = 0
    ratios = []
    details = []
    for sentence in split_sentences(case["answer"]):
        total += 1
        citations = [int(value) for value in CITATION_PATTERN.findall(sentence)]
        if not citations:
            details.append((sentence, "uncited", 0.0))
            continue
        with_citation += 1
        best_ratio = 0.0
        valid_citation = False
        for number in citations:
            if not 1 <= number <= len(case["chunks"]):
                invalid += 1
                continue
            valid_citation = True
            ratio = lexical_support(sentence, case["chunks"][number - 1])
            best_ratio = max(best_ratio, ratio)
        ratios.append(best_ratio)
        is_supported = valid_citation and best_ratio >= threshold
        supported += int(is_supported)
        details.append(
            (
                sentence,
                "supported" if is_supported else "unsupported",
                round(best_ratio, 2),
            )
        )
    return {
        "name": case["name"],
        "sentences": total,
        "with_citation": with_citation,
        "invalid": invalid,
        "supported": supported,
        "details": details,
        "ratios": ratios,
    }


def direct_revise(context: str, draft: str) -> str:
    return chat(
        [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": (
                    f"资料：\n{context}\n\n草稿：\n{draft}\n\n"
                    "请对照资料检查草稿中的事实错误，给出简洁的修正答案。"
                ),
            },
        ],
        temperature=0.0,
        max_tokens=140,
    ).strip()


def generate_verify_questions(draft: str) -> list[str]:
    text = chat(
        [
            {"role": "system", "content": "你是核实问题生成器，只输出 JSON 数组。 /no_think"},
            {
                "role": "user",
                "content": (
                    f"草稿：{draft}\n"
                    "请把草稿拆成需要对照资料核实的事实问题，最多 4 个，"
                    "只输出 JSON 字符串数组。"
                ),
            },
        ],
        temperature=0.0,
        max_tokens=200,
    )
    data = parse_json(text)
    if isinstance(data, list):
        questions = [
            str(item).strip()
            for item in data
            if isinstance(item, (str, int, float)) and str(item).strip()
        ]
        if questions:
            return questions[:4]
    return [f"请根据资料核实：{draft}"]


def answer_verify_question(context: str, question: str) -> str:
    return chat(
        [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": f"资料：\n{context}\n\n问题：{question}\n请只根据资料简洁回答。",
            },
        ],
        temperature=0.0,
        max_tokens=100,
    ).strip()


def cove_revise(context: str, draft: str) -> tuple[str, int, list[dict]]:
    questions = generate_verify_questions(draft)
    evidence = []
    for question in questions:
        verified = answer_verify_question(context, question)
        evidence.append({"question": question, "answer": verified})
    evidence_text = "\n".join(
        f"- 问：{item['question']}\n  核实：{item['answer']}"
        for item in evidence
    )
    revised = chat(
        [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": (
                    f"资料：\n{context}\n\n草稿：\n{draft}\n\n"
                    f"独立核实结果：\n{evidence_text}\n\n"
                    "请根据资料与核实结果修正草稿中的事实错误，"
                    "输出简洁的最终答案。"
                ),
            },
        ],
        temperature=0.0,
        max_tokens=160,
    ).strip()
    calls = 1 + len(questions) + 1
    return revised, calls, evidence


def keyword_ok(answer: str, expected: list[str]) -> bool:
    normalized = normalize(answer)
    return all(normalize(keyword) in normalized for keyword in expected)


def main() -> None:
    print("=" * 88)
    print("A. 引用归因检查")
    print("=" * 88)
    print(f"轻量 support：句内词项与引用块的重叠率 >= {SUPPORT_THRESHOLD}")
    citation_results = []
    for case in CITATION_CASES:
        result = evaluate_citation_case(case, SUPPORT_THRESHOLD)
        citation_results.append(result)
        print(
            f"\n[{case['name']}] 句数={result['sentences']} "
            f"有引用={result['with_citation']} 非法引用={result['invalid']} "
            f"supported={result['supported']}"
        )
        print(f"  答案：{case['answer']}")
        for sentence, status, ratio in result["details"]:
            print(f"    - {status:<11} overlap={ratio:.2f} | {sentence}")

    total_sentences = sum(r["sentences"] for r in citation_results)
    total_cited = sum(r["with_citation"] for r in citation_results)
    total_invalid = sum(r["invalid"] for r in citation_results)
    total_supported = sum(r["supported"] for r in citation_results)
    print("\n归因汇总：")
    print(
        f"  句子数={total_sentences} 有引用={total_cited} "
        f"有引用比例={total_cited / total_sentences:.0%}"
    )
    print(
        f"  非法引用编号={total_invalid} "
        f"supported={total_supported}/{total_sentences} "
        f"（{total_supported / total_sentences:.0%}）"
    )
    print("  阈值敏感性（supported 句子数）：")
    for threshold in (0.2, 0.3, 0.4, 0.5):
        supported = sum(
            evaluate_citation_case(case, threshold)["supported"]
            for case in CITATION_CASES
        )
        print(f"    threshold={threshold:.1f} -> {supported}/{total_sentences}")

    print("\n" + "=" * 88)
    print("B. CoVe：带错误草稿的事实修正")
    print("=" * 88)
    direct_fixed = 0
    cove_fixed = 0
    direct_calls = 0
    cove_calls = 0
    for case in COVE_CASES:
        direct_answer = direct_revise(case["context"], case["draft"])
        direct_ok = keyword_ok(direct_answer, case["expected"])
        direct_fixed += direct_ok
        direct_calls += 1

        cove_answer, calls, evidence = cove_revise(
            case["context"], case["draft"]
        )
        cove_ok = keyword_ok(cove_answer, case["expected"])
        cove_fixed += cove_ok
        cove_calls += calls

        print(f"\n[{case['name']}]")
        print(f"  草稿：{case['draft']}")
        print(f"  期望关键词：{case['expected']}")
        print(
            f"  Direct（{'正确' if direct_ok else '错误'}，1 call）：{direct_answer}"
        )
        print(f"  CoVe 核实问题：")
        for item in evidence:
            print(f"    - {item['question']} -> {item['answer']}")
        print(
            f"  CoVe（{'正确' if cove_ok else '错误'}，{calls} calls）：{cove_answer}"
        )

    print("\n" + "=" * 88)
    print("总结")
    print("=" * 88)
    print(
        f"  Direct revise：修正 {direct_fixed}/{len(COVE_CASES)}，"
        f"平均 {direct_calls / len(COVE_CASES):.1f} 次 LLM 调用"
    )
    print(
        f"  CoVe：修正 {cove_fixed}/{len(COVE_CASES)}，"
        f"平均 {cove_calls / len(COVE_CASES):.1f} 次 LLM 调用"
    )

    print(
        "\n说明：\n"
        "1. “有引用”不等于“引用正确”，要检查引用编号和句子依据；\n"
        "2. 词项重叠只是轻量 support 基线，阈值敏感，生产可用 NLI/LLM judge；\n"
        "3. CoVe 将草稿拆成核实问题并独立回答，减少“照抄原错误”的锚定；\n"
        "4. 草稿错误明显时 Direct revise 也能修正，CoVe 额外成本未必换来确定收益；\n"
        "5. 生产要按场景选策略，并保留证据 span、引用位置与人工复核。"
    )


if __name__ == "__main__":
    main()
