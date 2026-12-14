"""Lesson 07：RAFT 风格训练数据构造与干扰文档实验

RAFT（Retrieval Augmented Fine Tuning）的核心：
- 训练样本包含问题 + 相关文档 + 干扰文档
- 目标答案带思维链（先判断哪些文档相关、忽略干扰）并引用来源
- 让模型学会在检索有噪声时仍抓住证据，而不是只看“干净上下文”

本地 qwen3:8b 不适合在笔记本上做全量 SFT，本课做两件事：
1. 按 RAFT 格式构造 16 条 SFT JSONL 样本（workspace/lesson07/raft_dataset.jsonl）
2. 比较三种推理设置（仅 gold / gold+干扰 / RAFT-style prompt+干扰）：
   观察“只改 prompt”能否带来 RAFT 式的干扰鲁棒性

运行：
    uv run python 07_raft.py
"""

import json
import random
import re
from pathlib import Path

from domain_utils import chat
from rag_common import BASE_DIR, BM25, load_chunks, tokenize

WORKSPACE = BASE_DIR / "workspace" / "lesson07"
DATASET_PATH = WORKSPACE / "raft_dataset.jsonl"
ANSWERS_CACHE = WORKSPACE / "gold_answers.json"

SYSTEM = "你是文档问答助手，只根据给定资料回答。 /no_think"

EVAL_CASES = [
    {
        "query": "混合检索里的 RRF 怎么计算？",
        "groups": [["rank"], ["倒数", "排名", "融合"]],
    },
    {
        "query": "给 Agent 文件权限时应该做哪些安全措施？",
        "groups": [
            ["最小权限", "沙箱", "受限环境", "只暴露必要", "限制访问"],
            ["路径", "审批", "确认"],
        ],
    },
    {
        "query": "模型产生幻觉的常见原因和缓解办法有哪些？",
        "groups": [["训练数据", "知识"], ["缓解", "引用", "rag", "检索"]],
    },
    {
        "query": "MCP 的核心概念和价值是什么？",
        "groups": [["工具", "tools"], ["资源", "提示", "标准化", "复用"]],
    },
    {
        "query": "什么时候应该用 RAG，什么时候用微调？",
        "groups": [["更新", "频繁变化", "实时"], ["风格", "格式", "微调"]],
    },
    {
        "query": "BM25 中的 IDF 和 k1、b 分别控制什么？",
        "groups": [["饱和", "k1"], ["长度", "归一化", "b"]],
    },
    {
        "query": "HNSW 和 FAISS 是做什么的？",
        "groups": [["近似最近邻", "ann"], ["检索", "索引"]],
    },
    {
        "query": "分块大小和重叠窗口应该怎么选？",
        "groups": [["重叠", "10%", "20%"], ["块", "token", "语义"]],
    },
]


def load_eval_set() -> list[dict]:
    return json.loads(
        (BASE_DIR / "eval_queries.json").read_text(encoding="utf-8")
    )


def build_bm25(chunks: list[dict]) -> BM25:
    return BM25(
        [tokenize(chunk["text"]) + tokenize(chunk["heading"]) for chunk in chunks]
    )


def relevant_indices(item: dict, chunks: list[dict]) -> list[int]:
    return [
        index
        for index, chunk in enumerate(chunks)
        if chunk["source"] == item["source"]
        and item.get("gold", "") in chunk["text"]
    ]


def pick_distractors(
    query: str,
    relevant: set[int],
    gold_source: str,
    chunks: list[dict],
    bm25: BM25,
    count: int,
) -> list[int]:
    """选 BM25 排名高、既不是 gold 分块也不来自 gold 来源的 hard negatives。"""
    picked = []
    for _, index in bm25.top_k(query, count + len(relevant) + 20):
        if index in relevant or chunks[index]["source"] == gold_source:
            continue
        picked.append(index)
        if len(picked) >= count:
            break
    return picked


def format_docs(chunks: list[dict], indices: list[int]) -> str:
    lines = []
    for position, index in enumerate(indices, 1):
        chunk = chunks[index]
        lines.append(
            f"[D{position}] 来源：{chunk['source']}（{chunk['heading']}）\n"
            f"{chunk['text']}"
        )
    return "\n\n".join(lines)


def answer_with_gold(query: str, gold_chunk: dict) -> str:
    return chat(
        [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": (
                    f"资料：\n{gold_chunk['text']}\n\n"
                    f"问题：{query}\n"
                    "请只根据资料简洁回答。"
                ),
            },
        ],
        temperature=0.0,
        max_tokens=160,
    ).strip()


def build_dataset(
    eval_set: list[dict], chunks: list[dict]
) -> list[dict]:
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    answers = {}
    if ANSWERS_CACHE.exists():
        answers = json.loads(ANSWERS_CACHE.read_text(encoding="utf-8"))

    bm25 = build_bm25(chunks)
    examples = []
    rng = random.Random(7)
    for item in eval_set:
        query = item["query"]
        relevant = relevant_indices(item, chunks)
        gold_index = min(relevant)
        distractors = pick_distractors(
            query, set(relevant), item["source"], chunks, bm25, count=3
        )
        indices = [gold_index] + distractors
        rng.shuffle(indices)
        gold_position = indices.index(gold_index) + 1
        gold_label = f"D{gold_position}"

        if query not in answers:
            answers[query] = answer_with_gold(query, chunks[gold_index])
            ANSWERS_CACHE.write_text(
                json.dumps(answers, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        context = format_docs(chunks, indices)
        output = (
            "##Reasoning:\n"
            f"问题询问“{query}”。逐一检查候选文档后，只有 {gold_label} 包含"
            f"回答该问题所需的关键信息。其余文档与该问题无关，应忽略。\n"
            "##Answer:\n"
            f"{answers[query]}\n"
            f"引用：{gold_label}"
        )
        examples.append(
            {
                "instruction": (
                    "你会看到若干资料文档（可能包含干扰文档）。请先判断哪些文档"
                    "与问题相关、忽略无关文档，然后逐步推理并给出简洁答案，"
                    "最后引用相关文档编号。"
                ),
                "input": f"资料：\n{context}\n\n问题：{query}",
                "output": output,
                "meta": {
                    "query": query,
                    "gold_source": item["source"],
                    "gold_doc": gold_label,
                    "relevant_count": len(relevant),
                    "distractor_sources": [
                        chunks[index]["source"] for index in distractors
                    ],
                },
            }
        )

    with DATASET_PATH.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")
    return examples


def standard_prompt(query: str, context: str) -> str:
    return (
        f"资料：\n{context}\n\n"
        f"问题：{query}\n"
        "请只根据资料简洁回答。"
    )


def raft_prompt(query: str, context: str) -> str:
    return (
        "下面给出若干资料文档，其中可能包含与问题无关的干扰文档。\n"
        "请先判断哪些文档与问题相关并忽略无关文档，再一步步推理，"
        "最后给出简洁答案，并注明引用的文档编号。\n"
        "输出格式：\n"
        "##Reasoning:\n...\n"
        "##Answer:\n...\n"
        "引用：D#\n\n"
        f"资料：\n{context}\n\n"
        f"问题：{query}"
    )


def matches_groups(text: str, groups: list[list[str]]) -> bool:
    normalized = "".join(text.lower().split())
    return all(
        any(
            "".join(keyword.lower().split()) in normalized
            for keyword in group
        )
        for group in groups
    )


def extract_answer(text: str) -> str:
    match = re.search(r"##Answer:\s*(.*?)(?:\n引用：|\Z)", text, re.S)
    return match.group(1).strip() if match else text.strip()


def clean_citation(text: str) -> str:
    match = re.search(r"引用[：:]\s*(D\d+)", text)
    return match.group(1) if match else ""


def main() -> None:
    eval_set = load_eval_set()
    chunks = load_chunks()
    print("=" * 92)
    print("RAFT 风格数据构造与干扰文档实验")
    print("=" * 92)

    examples = build_dataset(eval_set, chunks)
    print(f"已生成 {len(examples)} 条 RAFT 风格 SFT 样本：{DATASET_PATH}")
    first = examples[0]
    print("\n样例（截断显示）：")
    print(f"  instruction: {first['instruction'][:60]}...")
    print(f"  meta: {first['meta']}")
    print(f"  output: {first['output'][:260].replace(chr(10), ' | ')}")

    bm25 = build_bm25(chunks)
    by_query = {item["query"]: item for item in eval_set}
    rng = random.Random(11)

    conditions = ["gold_only", "standard+distractors", "raft_prompt+distractors"]
    stats = {
        name: {"correct": 0, "citation_ok": 0, "context_chars": [], "rows": []}
        for name in conditions
    }

    for case in EVAL_CASES:
        query = case["query"]
        item = by_query[query]
        relevant = relevant_indices(item, chunks)
        gold_index = min(relevant)
        distractors = pick_distractors(
            query, set(relevant), item["source"], chunks, bm25, count=4
        )
        indices = [gold_index] + distractors
        rng.shuffle(indices)
        gold_label = f"D{indices.index(gold_index) + 1}"
        context = format_docs(chunks, indices)
        gold_only_context = format_docs(chunks, [gold_index]).replace(
            "[D1]", "[D1]"
        )

        prompts = {
            "gold_only": standard_prompt(query, gold_only_context),
            "standard+distractors": standard_prompt(query, context),
            "raft_prompt+distractors": raft_prompt(query, context),
        }
        print("\n" + "-" * 92)
        print(f"问题：{query}（gold={gold_label} {item['source']}）")
        for name in conditions:
            response = chat(
                [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": prompts[name]},
                ],
                temperature=0.0,
                max_tokens=320,
            ).strip()
            answer = (
                extract_answer(response)
                if name.startswith("raft")
                else response
            )
            correct = matches_groups(answer, case["groups"])
            citation = clean_citation(response) if name.startswith("raft") else ""
            citation_ok = citation == gold_label if name.startswith("raft") else None
            context_chars = len(prompts[name])
            stats[name]["correct"] += int(correct)
            stats[name]["context_chars"].append(context_chars)
            if citation_ok is not None:
                stats[name]["citation_ok"] += int(citation_ok)
            stats[name]["rows"].append(
                {
                    "query": query,
                    "correct": correct,
                    "answer": answer,
                    "citation": citation,
                    "gold_label": gold_label,
                }
            )
            mark = "✓" if correct else "✗"
            extra = (
                f" citation={citation or '无'}(gold={gold_label})"
                if name.startswith("raft")
                else ""
            )
            print(
                f"  {mark} {name:<24} 字符={context_chars:>4}{extra} "
                f"答案={answer[:70].replace(chr(10), ' ')}"
            )

    print("\n" + "=" * 92)
    print("汇总（8 条问题）")
    print("=" * 92)
    print(f"{'设置':<26} {'答案正确率':>10} {'平均 prompt 字符':>16} {'引用正确':>10}")
    print("-" * 68)
    for name in conditions:
        row = stats[name]
        citation_text = (
            f"{row['citation_ok']}/{len(EVAL_CASES)}"
            if name.startswith("raft")
            else "—"
        )
        print(
            f"{name:<26} {row['correct'] / len(EVAL_CASES):>9.0%} "
            f"{sum(row['context_chars']) / len(row['context_chars']):>16.1f} "
            f"{citation_text:>10}"
        )

    print(
        "\n说明：\n"
        "1. RAFT 的训练数据包含 gold + 干扰文档 + 带引用的推理链；\n"
        "2. 本课没有真正微调 qwen3，只验证数据格式和 prompt 级对照；\n"
        "3. prompt 只能提醒模型“忽略干扰”，不能替代 RAFT 的监督微调；\n"
        "4. 强干扰文档上如果 baseline 已经很高，说明任务太简单，需更难负例；\n"
        "5. 真正 RAFT 要评估：去干扰后的准确率、引用正确率、无检索/有检索切换；\n"
        "6. 合成思维链可能引入错误，生产要过滤/校验或人工抽检。"
    )


if __name__ == "__main__":
    main()
