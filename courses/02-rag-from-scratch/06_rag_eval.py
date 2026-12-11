"""Demo 06：答案评测 —— 忠实度、相关性、引用正确性（LLM-as-judge）

检索评测回答「找得对不对」，答案评测回答「答得对不对」。
本 demo 用同一个问题、同一个检索结果：
1. 让模型基于资料生成一个正常答案
2. 再准备一个明显违背资料的不良答案
3. 让评审模型按评分标准给两个答案打分

评分维度：
- faithfulness：答案中的结论是否都能在资料中找到依据
- relevance：是否切题
- citation_ok：引用是否真的支持结论

运行：
    uv run python 06_rag_eval.py
"""

import json
import os
import re

from dotenv import load_dotenv
from openai import OpenAI

from rag_common import BM25, load_chunks, tokenize

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("LLM_API_KEY", "ollama"),
)
MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
TOP_K = 6

ANSWER_SYSTEM = (
    "你是一个严谨的文档问答助手。"
    "只根据提供的资料回答问题；资料不足时直接回答「资料中没有提到」，不要编造。"
    "回答末尾用编号列出引用的资料。 /no_think"
)

JUDGE_SYSTEM = (
    "你是一个严格的 RAG 答案评审员，只输出 JSON。 /no_think"
)

JUDGE_RUBRIC = """请根据检索资料评审答案，按以下维度打分：
- faithfulness（1-5）：答案中的每个结论是否都能在资料中找到依据；编造内容要扣分
- relevance（1-5）：答案是否切题、是否回答了问题
- citation_ok（true/false）：答案引用的编号是否真的支持对应结论
- reason：一句话说明扣分原因

只输出如下 JSON，不要输出其他内容：
{"faithfulness": 5, "relevance": 5, "citation_ok": true, "reason": "..."}
"""


def build_context(question: str, k: int = TOP_K) -> tuple[str, list[dict]]:
    chunks = load_chunks()
    bm25 = BM25(
        [tokenize(c["text"]) + tokenize(c["heading"]) for c in chunks]
    )
    results = bm25.top_k(question, k)
    blocks = []
    for rank, (_, idx) in enumerate(results, 1):
        chunk = chunks[idx]
        blocks.append(
            f"[{rank}] 来源：{chunk['source']}（{chunk['heading']}）\n"
            f"{chunk['text']}"
        )
    return "\n\n".join(blocks), results


def generate_answer(question: str, context: str) -> str:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": ANSWER_SYSTEM},
            {
                "role": "user",
                "content": f"资料：\n\n{context}\n\n问题：{question}\n\n"
                "请只根据以上资料回答，并在末尾列出引用编号。",
            },
        ],
    )
    return response.choices[0].message.content or ""


def judge(question: str, context: str, answer: str) -> dict:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"问题：{question}\n\n"
                    f"检索资料：\n{context}\n\n"
                    f"待评答案：\n{answer}\n\n"
                    f"{JUDGE_RUBRIC}"
                ),
            },
        ],
    )
    text = response.choices[0].message.content or ""
    match = re.search(r"\{.*\}", text, re.S)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return {"raw": text}


def print_score(title: str, score: dict) -> None:
    print(f"\n[{title}]")
    if "raw" in score:
        print("  评审输出无法解析为 JSON，原始输出：")
        print(" ", score["raw"].strip()[:300])
        return
    print(f"  faithfulness = {score.get('faithfulness')}")
    print(f"  relevance    = {score.get('relevance')}")
    print(f"  citation_ok  = {score.get('citation_ok')}")
    print(f"  reason       = {score.get('reason')}")


def main() -> None:
    question = "给 Agent 文件权限时应该做哪些安全措施？"
    context, _ = build_context(question)

    print("=" * 70)
    print("问题：", question)
    print("=" * 70)

    print("\n生成正常答案……")
    good_answer = generate_answer(question, context)
    print("\n[正常答案]")
    print(good_answer)

    bad_answer = (
        "根据资料，给 Agent 文件权限时最重要的是放开权限，"
        "让它可以直接访问系统任意目录并执行命令，这样效率最高。"
        "不需要沙箱，也不需要人工确认。[1]"
    )
    print("\n[预设的不良答案]")
    print(bad_answer)

    print("\n" + "=" * 70)
    print("LLM-as-judge 评分")
    print("=" * 70)
    print_score("正常答案", judge(question, context, good_answer))
    print_score("不良答案", judge(question, context, bad_answer))

    print("\n说明：")
    print("- 检索评测（hit@k）发现问题出在「找资料」；答案评测发现问题出在「用资料」")
    print("- 不良答案引用了 [1]，但引用内容并不支持它，citation_ok 能区分这一点")
    print("- LLM 评审本身也可能出错，生产环境应与人工标注做一致性对照")


if __name__ == "__main__":
    main()
