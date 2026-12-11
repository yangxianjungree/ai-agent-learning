"""Lesson 02：答案评测

检索评测回答「找得对不对」，答案评测回答「答得对不对」。

本课对 4 个问题生成答案，并用 LLM 评审 + 规则检查两条线评估：
- LLM 评审：faithfulness（是否有资料依据）、relevance（是否切题）、
  citation_ok（引用是否支持结论）
- 规则检查：是否出现引用编号、编号是否越界、RRF 公式是否包含 k 与 60

最后额外放一个明显错误的答案，观察评审是否能抓住。

运行：
    uv run python 02_answer_eval.py
"""

import json
import os
import re

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

from dense_retrieval import QUERY_INSTRUCTION, build_or_load_index, embed_texts
from rag_common import BM25, load_chunks, tokenize

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("LLM_API_KEY", "ollama"),
)
MODEL = os.getenv("LLM_MODEL", "qwen3:8b")

TOP_K = 6
RRF_K = 60

QUESTIONS = [
    "混合检索里的 RRF 怎么计算？",
    "给 Agent 文件权限时应该做哪些安全措施？",
    "BM25 和向量检索各自擅长什么？",
    "什么时候应该用 RAG，什么时候用微调？",
]

SYSTEM = "你是一个严谨的文档问答助手，只依据资料回答并标注引用编号。 /no_think"
JUDGE_SYSTEM = "你是一个严格的 RAG 答案评审，只输出 JSON。 /no_think"


def chat(messages: list[dict], temperature: float = 0.2) -> str:
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=temperature,
    )
    return response.choices[0].message.content or ""


def build_contexts(chunks: list[dict], vectors: np.ndarray):
    bm25 = BM25(
        [tokenize(c["text"]) + tokenize(c["heading"]) for c in chunks]
    )

    def search(query: str, k: int = TOP_K) -> list[int]:
        query_vector = embed_texts([QUERY_INSTRUCTION + query])[0]
        dense_scores = vectors @ query_vector
        dense_order = np.argsort(-dense_scores)[: k * 2]
        dense_ranked = [(float(dense_scores[i]), int(i)) for i in dense_order]
        bm25_ranked = bm25.top_k(query, k * 2)

        scores: dict[int, float] = {}
        for ranked, weight in [(bm25_ranked, 2.0), (dense_ranked, 1.0)]:
            for rank, (_, idx) in enumerate(ranked, 1):
                scores[idx] = scores.get(idx, 0.0) + weight / (RRF_K + rank)
        ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        return [idx for idx, _ in ordered[:k]]

    return search


def citation_check(answer: str, context_count: int) -> dict:
    refs = [int(x) for x in re.findall(r"\[(\d+)\]", answer)]
    return {
        "has_citation": bool(refs),
        "citation_valid": bool(refs) and all(1 <= r <= context_count for r in refs),
        "refs": refs,
    }


def judge(question: str, context: str, answer: str) -> dict:
    prompt = (
        f"问题：{question}\n\n资料：\n{context}\n\n待评答案：\n{answer}\n\n"
        "请评分：\n"
        "- faithfulness（1-5）：答案中的结论是否都能在资料中找到依据，编造要扣分\n"
        "- relevance（1-5）：是否切题、是否回答了问题\n"
        "- citation_ok（true/false）：引用编号是否真的支持对应结论\n"
        "- reason：一句话说明\n"
        '只输出 JSON：{"faithfulness":5,"relevance":5,"citation_ok":true,"reason":"..."}'
    )
    text = chat(
        [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
    )
    match = re.search(r"\{.*\}", text, re.S)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return {"faithfulness": None, "relevance": None, "citation_ok": None, "reason": text}


def answer_question(question: str, context: str) -> str:
    return chat(
        [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": (
                    f"资料：\n{context}\n\n问题：{question}\n\n"
                    "请只根据资料回答，并在末尾列出引用编号。"
                ),
            },
        ]
    )


def main() -> None:
    chunks = load_chunks()
    vectors = build_or_load_index(chunks)
    search = build_contexts(chunks, vectors)

    rows = []
    for question in QUESTIONS:
        indices = search(question)
        context = "\n\n".join(
            f"[{rank}] 来源：{chunks[idx]['source']}（{chunks[idx]['heading']}）\n"
            f"{chunks[idx]['text']}"
            for rank, idx in enumerate(indices, 1)
        )
        answer = answer_question(question, context)
        score = judge(question, context, answer)
        check = citation_check(answer, len(indices))

        extra = ""
        if "RRF" in question:
            normalized = answer.replace(" ", "")
            formula_ok = "k+rank" in normalized and "60" in answer
            extra = f"  formula_ok={formula_ok}"

        rows.append((question, answer, score, check, extra))
        print("\n" + "=" * 72)
        print("问题：", question)
        print("=" * 72)
        print(answer)
        print(
            f"\n评审：faithfulness={score.get('faithfulness')} "
            f"relevance={score.get('relevance')} "
            f"citation_ok={score.get('citation_ok')}"
        )
        print(
            f"规则：has_citation={check['has_citation']} "
            f"citation_valid={check['citation_valid']}{extra}"
        )

    # 故意错误答案
    bad_question = QUESTIONS[0]
    bad_indices = search(bad_question)
    bad_context = "\n\n".join(
        f"[{rank}] 来源：{chunks[idx]['source']}（{chunks[idx]['heading']}）\n"
        f"{chunks[idx]['text']}"
        for rank, idx in enumerate(bad_indices, 1)
    )
    bad_answer = (
        "RRF 的计算方式是把所有检索器的原始分数直接相加，"
        "然后取排名前 k 个；k 一般取 10。[1]"
    )
    bad_score = judge(bad_question, bad_context, bad_answer)
    bad_check = citation_check(bad_answer, len(bad_indices))
    bad_normalized = bad_answer.replace(" ", "")
    bad_formula_ok = "k+rank" in bad_normalized and "60" in bad_answer

    print("\n" + "=" * 72)
    print("故意错误答案")
    print("=" * 72)
    print(bad_answer)
    print(
        f"\n评审：faithfulness={bad_score.get('faithfulness')} "
        f"relevance={bad_score.get('relevance')} "
        f"citation_ok={bad_score.get('citation_ok')}"
    )
    print(
        f"规则：has_citation={bad_check['has_citation']} "
        f"citation_valid={bad_check['citation_valid']} "
        f"formula_ok={bad_formula_ok}"
    )
    print(
        "\n注意：这次 LLM 评审没有抓住明显错误（给了 5/5/True），"
        "而规则检查（公式必须包含 k+rank 与 60）能直接判错。\n"
        "这就是 Lesson 03 的主题：评审不是确定性函数，"
        "能用规则校验的事实不要交给模型。"
    )

    valid = [row[2] for row in rows if row[2].get("faithfulness") is not None]
    print("\n" + "=" * 72)
    print("汇总（4 个正常答案）")
    print("=" * 72)
    if valid:
        print(
            f"  平均 faithfulness："
            f"{sum(s['faithfulness'] for s in valid)/len(valid):.2f}"
        )
        print(
            f"  平均 relevance："
            f"{sum(s['relevance'] for s in valid)/len(valid):.2f}"
        )
        print(
            f"  citation_ok 通过率："
            f"{sum(bool(s.get('citation_ok')) for s in valid)/len(valid):.0%}"
        )
    print(
        "\n说明：LLM 评审也会漏检，所以本课同时保留规则检查；"
        "规则能抓住的（如公式缺 k、引用越界）不要交给模型判。"
    )


if __name__ == "__main__":
    main()
