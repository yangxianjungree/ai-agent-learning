"""Lesson 07：RAGAS 风格答案评测 —— context precision/recall + faithfulness

RAGAS 把 RAG 质量拆成几个可解释的维度：

- context precision：检索到的上下文里，相关内容是否排在前面
- context recall：参考答案里的要点，有多少能被上下文支持
- faithfulness：生成答案里的结论，有多少能被上下文支持
- answer relevance：答案是否直接回答了问题

本课在 4 条单跳问题上实现一个轻量版：
1. Hybrid 检索 top-6
2. qwen3 生成带引用的答案
3. context precision 用 gold 文本确定性判定
4. context recall / faithfulness 用严格归因评审逐句判断
5. answer relevance 用 LLM 评分 + embedding 相似度双通道

最后加一个故意编造的答案，观察 faithfulness 是否下降。

运行：
    uv run python 07_ragas_style_eval.py
"""

import re

import numpy as np

from dense_retrieval import (
    QUERY_INSTRUCTION,
    build_or_load_index,
    embed_texts,
)
from eval_utils import (
    build_hybrid_search,
    chat,
    format_context,
)
from rag_common import load_chunks, split_sentences

TOP_K = 6

CASES = [
    {
        "question": "上下文太长会带来什么问题？截断和摘要各有什么缺点？",
        "source": "03-context-management.md",
        "gold": "早期信息会被直接丢弃",
        "reference": (
            "上下文太长会让 prompt token 变多，费用和延迟上升，"
            "超过窗口还会请求失败。截断只保留最近消息，简单但会丢失早期信息；"
            "摘要压缩能保留关键事实，但需要额外模型调用，"
            "并可能丢失细节或引入错误。还可以把长期记忆放到外部存储，"
            "或裁剪工具结果。"
        ),
    },
    {
        "question": "混合检索里的 RRF 怎么计算？",
        "source": "09-hybrid-search.md",
        "gold": "1/(k + rank)",
        "reference": (
            "RRF 把每个文档在各检索器中的排名取倒数后求和，"
            "公式是 score = Σ 1/(k + rank)，k 通常取 60。"
            "它不需要对齐不同检索器的分数量纲，简单且稳定。"
        ),
    },
    {
        "question": "给 Agent 文件权限时应该做哪些安全措施？",
        "source": "14-safety.md",
        "gold": "拦截 ../ 和绝对路径",
        "reference": (
            "应遵循最小权限，只开放任务必需的目录和工具；"
            "用沙箱规范化路径，拦截 ../ 和绝对路径，限制网络和文件系统；"
            "写操作、删除、对外发送和支付等高风险动作需要人类审批；"
            "检索到的外部内容要当作不可信数据，防止提示词注入。"
        ),
    },
    {
        "question": "什么时候应该用 RAG，什么时候用微调？",
        "source": "16-fine-tuning-vs-rag.md",
        "gold": "知识频繁变化",
        "reference": (
            "RAG 适合知识频繁变化、需要引用来源、涉及私有文档、"
            "希望快速更新的场景；微调适合改变行为风格、输出格式、"
            "领域术语用法，或让小模型在特定任务上更好。"
            "微调不适合注入大量事实知识，两者可以组合。"
        ),
    },
]

SYSTEM = "你是一个严谨的文档问答助手，只依据资料回答并标注引用编号。 /no_think"
JUDGE_SYSTEM = "你是一个严格的归因评审，只输出 YES 或 NO。 /no_think"


def claims_of(text: str) -> list[str]:
    parts = split_sentences(text)
    return [part for part in parts if len(part.strip()) >= 8]


def judge_support(claim: str, context: str) -> bool:
    """判断一句话是否完全由资料支持。"""
    prompt = (
        f"资料：\n{context}\n\n"
        f"待判断句子：{claim}\n\n"
        "这句话中的事实是否完全由资料支持？"
        "只输出 YES 或 NO，不要解释。"
    )
    text = chat(
        [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        max_tokens=10,
    )
    normalized = text.strip().upper()
    return normalized.startswith("YES") or normalized.startswith("是")


def support_rate(claims: list[str], context: str) -> tuple[float, list[bool]]:
    if not claims:
        return 0.0, []
    flags = [judge_support(claim, context) for claim in claims]
    return sum(flags) / len(flags), flags


def context_precision(
    indices: list[int], chunks: list[dict], case: dict
) -> float:
    """相关内容越靠前分数越高；只把包含 gold 的块视为相关。"""
    flags = [
        chunks[index]["source"] == case["source"]
        and case["gold"] in chunks[index]["text"]
        for index in indices
    ]
    hits = 0
    precision_sum = 0.0
    for rank, flag in enumerate(flags, 1):
        if not flag:
            continue
        hits += 1
        precision_sum += hits / rank
    return precision_sum / hits if hits else 0.0


def answer_relevance_llm(question: str, answer: str) -> float:
    prompt = (
        f"问题：{question}\n\n答案：{answer}\n\n"
        "请判断答案是否直接、完整地回答了问题，给 1-5 分。"
        "只输出一个数字。"
    )
    text = chat(
        [
            {"role": "system", "content": "你是答案相关性评审，只输出数字。 /no_think"},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        max_tokens=10,
    )
    match = re.search(r"[1-5]", text)
    return int(match.group(0)) / 5 if match else 0.0


def answer_relevance_embedding(question: str, answer: str) -> float:
    query_vector = embed_texts([QUERY_INSTRUCTION + question])[0]
    answer_vector = embed_texts([answer])[0]
    return float(query_vector @ answer_vector)


def generate_answer(question: str, context: str) -> str:
    return chat(
        [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": (
                    f"资料：\n{context}\n\n问题：{question}\n\n"
                    "请只根据资料回答，并在结论后用 [编号] 标注引用。"
                ),
            },
        ],
        temperature=0.2,
        max_tokens=350,
    )


def main() -> None:
    chunks = load_chunks()
    vectors = build_or_load_index(chunks)
    search = build_hybrid_search(chunks, vectors)

    rows = []
    for case in CASES:
        question = case["question"]
        indices = search(question, TOP_K)
        context = format_context(chunks, indices)
        answer = generate_answer(question, context)

        precision = context_precision(indices, chunks, case)

        reference_claims = claims_of(case["reference"])
        recall, recall_flags = support_rate(reference_claims, context)

        answer_claims = claims_of(answer)
        faithfulness, faithfulness_flags = support_rate(answer_claims, context)

        relevance_llm = answer_relevance_llm(question, answer)
        relevance_embedding = answer_relevance_embedding(question, answer)

        rows.append(
            {
                "question": question,
                "indices": indices,
                "answer": answer,
                "precision": precision,
                "recall": recall,
                "faithfulness": faithfulness,
                "relevance_llm": relevance_llm,
                "relevance_embedding": relevance_embedding,
                "recall_flags": recall_flags,
                "faithfulness_flags": faithfulness_flags,
            }
        )

        print("\n" + "=" * 84)
        print("问题：", question)
        print("=" * 84)
        print("检索来源：")
        for rank, index in enumerate(indices, 1):
            chunk = chunks[index]
            print(f"  [{rank}] {chunk['source']} / {chunk['heading']}")
        print("\n答案：")
        print(answer)
        print(
            f"\ncontext precision={precision:.2f}  "
            f"context recall={recall:.2f}  "
            f"faithfulness={faithfulness:.2f}  "
            f"relevance(LLM)={relevance_llm:.2f}  "
            f"relevance(emb)={relevance_embedding:.2f}"
        )
        for claim, flag in zip(reference_claims, recall_flags):
            if not flag:
                print(f"  未被上下文覆盖的参考要点：{claim}")

    print("\n" + "=" * 84)
    print("汇总")
    print("=" * 84)
    print(
        f"{'问题':<34} {'ctx P':>6} {'ctx R':>6} "
        f"{'faith':>6} {'rel LLM':>8} {'rel emb':>8}"
    )
    print("-" * 74)
    for row in rows:
        question = row["question"]
        if len(question) > 30:
            question = question[:30] + "…"
        print(
            f"{question:<34} {row['precision']:>6.2f} {row['recall']:>6.2f} "
            f"{row['faithfulness']:>6.2f} {row['relevance_llm']:>8.2f} "
            f"{row['relevance_embedding']:>8.2f}"
        )

    averages = {
        "precision": sum(row["precision"] for row in rows) / len(rows),
        "recall": sum(row["recall"] for row in rows) / len(rows),
        "faithfulness": sum(row["faithfulness"] for row in rows) / len(rows),
        "relevance_llm": sum(row["relevance_llm"] for row in rows) / len(rows),
        "relevance_embedding": sum(
            row["relevance_embedding"] for row in rows
        ) / len(rows),
    }
    print("-" * 74)
    print(
        f"{'平均':<34} {averages['precision']:>6.2f} {averages['recall']:>6.2f} "
        f"{averages['faithfulness']:>6.2f} {averages['relevance_llm']:>8.2f} "
        f"{averages['relevance_embedding']:>8.2f}"
    )

    # 故意编造的答案
    bad_case = CASES[0]
    bad_indices = search(bad_case["question"], TOP_K)
    bad_context = format_context(chunks, bad_indices)
    bad_answer = (
        "上下文窗口没有长度限制，截断不会丢失任何信息，"
        "摘要压缩也不需要额外调用模型。[1]"
    )
    bad_claims = claims_of(bad_answer)
    bad_faithfulness, bad_flags = support_rate(bad_claims, bad_context)

    print("\n" + "=" * 84)
    print("故意编造的答案")
    print("=" * 84)
    print(bad_answer)
    print(f"faithfulness={bad_faithfulness:.2f}")
    for claim, flag in zip(bad_claims, bad_flags):
        print(f"  {'支持' if flag else '不支持'}：{claim}")

    evasive_answer = "这个问题涉及很多方面，建议查阅更多资料。"
    evasive_llm = answer_relevance_llm(bad_case["question"], evasive_answer)
    evasive_embedding = answer_relevance_embedding(
        bad_case["question"], evasive_answer
    )
    print("\n" + "=" * 84)
    print("回避问题的答案（相关性对照）")
    print("=" * 84)
    print(evasive_answer)
    print(
        f"relevance(LLM)={evasive_llm:.2f}  "
        f"relevance(emb)={evasive_embedding:.2f}"
    )

    print(
        "\n说明：\n"
        "1. context precision 奖励相关上下文排在前面；\n"
        "2. context recall 看参考答案的要点是否被检索上下文覆盖；\n"
        "3. faithfulness 看生成答案的每句话是否有上下文依据；\n"
        "4. answer relevance 用 LLM 评分和 embedding 相似度互相校验；\n"
        "5. 归因评审要逐句、低温度、明确 YES/NO，否则容易漏检；\n"
        "6. 4 条样本只能演示流程，生产需要更大规模、人工校准和置信区间。"
    )


if __name__ == "__main__":
    main()
