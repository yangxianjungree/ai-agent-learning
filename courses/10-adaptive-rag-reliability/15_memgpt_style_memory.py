"""Lesson 15：MemGPT/Letta 风格分层记忆

MemGPT 的核心不是“把所有历史塞进 prompt”，而是像操作系统一样管理记忆：
- Core Memory：始终在上下文中的少量关键事实（可编辑、容量有限）
- Archival Memory：外部长期记忆，按需检索
- 记忆写入/更新：从对话中抽取事实，冲突时覆盖旧事实

本课用 6 条含事实的对话 + 7 条噪声消息，模拟长对话：
1. No memory：只看当前问题
2. Sliding window：只看最后 2 条消息
3. Full history：把全部历史塞进 prompt
4. MemGPT-lite：qwen3 抽取事实 → core 容量 2 条 + archival 向量召回 top-2

然后问 5 个需要早期事实或更新后事实的问题，比较正确率与上下文长度。

运行：
    uv run python 15_memgpt_style_memory.py
"""

import json
from pathlib import Path

import numpy as np

from course_utils import chat, parse_json
from dense_retrieval import QUERY_INSTRUCTION, embed_texts
from rag_common import BASE_DIR

WORKSPACE = BASE_DIR / "workspace" / "lesson15"
FACTS_CACHE = WORKSPACE / "extracted_facts.json"
CORE_LIMIT = 2
ARCHIVAL_TOP_K = 2

SYSTEM = "你是严谨的个人助手，只根据记忆回答。 /no_think"
EXTRACT_SYSTEM = "你是记忆抽取器，只输出 JSON 数组。 /no_think"

CONVERSATION = [
    "你好，我叫小林，正在准备 RAG 相关的面试。",
    "回答我时请用中文，尽量简洁。",
    "我们团队生产环境用 PostgreSQL，embedding 用的是 qwen3-embedding:0.6b。",
    "这个月预算上限是 300 元。",
    "今天天气不错。",
    "中午吃了牛肉面。",
    "刚才会议推迟了。",
    "周末打算去爬山。",
    "这段代码风格看起来还可以。",
    "空调温度有点低。",
    "对了，预算调整为每月 500 元，覆盖之前的 300 元。",
    "刚才同事说周五团建。",
    "明天记得带伞。",
]

QUESTIONS = [
    {
        "query": "我们生产数据库用的是什么？",
        "keywords": ["postgresql", "postgres"],
    },
    {
        "query": "现在每月的预算上限是多少？",
        "keywords": ["500"],
    },
    {
        "query": "我喜欢用什么语言回答？",
        "keywords": ["中文"],
    },
    {
        "query": "我在准备什么面试？",
        "keywords": ["rag"],
    },
    {
        "query": "embedding 用的是什么模型？",
        "keywords": ["qwen3-embedding", "qwen3embedding"],
    },
]

CANONICAL_TOPICS = [
    ("预算", ("预算", "300", "500")),
    ("个人背景", ("我叫", "面试", "姓名", "背景")),
    ("回答偏好", ("回答", "语言", "简洁", "偏好")),
    ("生产数据库", ("postgres", "数据库")),
    ("embedding模型", ("embedding", "向量模型")),
]


def extract_facts(message: str, cache: dict) -> list[dict]:
    if message in cache:
        return cache[message]
    prompt = (
        "从下面这条用户消息中提取值得长期记住的个人事实："
        "姓名、目标、回答偏好、技术栈、预算/约束等。\n"
        "忽略寒暄、天气、吃饭、会议、闲聊。\n"
        "只输出 JSON 数组，每个元素："
        '{"topic":"简短主题","fact":"一条事实"}；没有事实则输出 []。\n\n'
        f"消息：{message}"
    )
    text = chat(
        [
            {"role": "system", "content": EXTRACT_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        max_tokens=160,
    )
    data = parse_json(text)
    facts = []
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and item.get("fact"):
                facts.append(
                    {
                        "topic": str(item.get("topic", "其他")).strip() or "其他",
                        "fact": str(item["fact"]).strip(),
                    }
                )
    cache[message] = facts
    return facts


def canonical_topic(topic: str, fact: str) -> str:
    haystack = f"{topic} {fact}".lower()
    for canonical, markers in CANONICAL_TOPICS:
        if any(marker in haystack for marker in markers):
            return canonical
    return topic


class MemGPTMemory:
    def __init__(self, core_limit: int = CORE_LIMIT):
        self.core_limit = core_limit
        self.facts: dict[str, dict] = {}
        self.history: list[dict] = []
        self.clock = 0

    def write(self, facts: list[dict]) -> None:
        merged: list[tuple[str, str]] = []
        for item in facts:
            topic = canonical_topic(item["topic"], item["fact"])
            fact = item["fact"]
            if merged and merged[-1][0] == topic:
                merged[-1] = (topic, merged[-1][1] + "；" + fact)
            else:
                merged.append((topic, fact))

        self.clock += 1
        for topic, fact in merged:
            if topic in self.facts:
                old = self.facts[topic]
                if old["fact"] != fact:
                    self.history.append(
                        {"topic": topic, "old": old["fact"], "new": fact}
                    )
                    old["fact"] = fact
                    old["version"] += 1
            else:
                self.facts[topic] = {
                    "fact": fact,
                    "version": 1,
                }
            self.facts[topic]["recency"] = self.clock

    def core_text(self) -> str:
        ordered = sorted(
            self.facts.items(),
            key=lambda pair: (-pair[1]["recency"], pair[0]),
        )
        core = ordered[: self.core_limit]
        return "\n".join(f"- {topic}: {info['fact']}" for topic, info in core)

    def build_index(self) -> None:
        if not self.facts:
            return
        topics = list(self.facts)
        texts = [self.facts[topic]["fact"] for topic in topics]
        vectors = embed_texts(texts)
        for topic, vector in zip(topics, vectors):
            self.facts[topic]["vector"] = vector

    def recall(self, query: str, top_k: int = ARCHIVAL_TOP_K) -> list[str]:
        if not self.facts:
            return []
        query_vector = embed_texts([QUERY_INSTRUCTION + query])[0]
        scored = []
        for topic, info in self.facts.items():
            score = float(np.dot(info["vector"], query_vector))
            scored.append((score, topic, info["fact"]))
        scored.sort(reverse=True)
        return [f"- {topic}: {fact}" for _, topic, fact in scored[:top_k]]


def answer_question(question: str, memory_text: str) -> str:
    prompt = (
        f"下面是你的长期记忆：\n{memory_text or '（无）'}\n\n"
        "请根据长期记忆简洁回答用户问题。"
        "如果记忆里明确有答案，请直接给出；只有记忆确实没有相关信息时才回答“不知道”。\n\n"
        f"问题：{question}"
    )
    return chat(
        [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        max_tokens=100,
    ).strip()


def normalize(text: str) -> str:
    return "".join(text.lower().split())


def is_correct(answer: str, keywords: list[str]) -> bool:
    normalized = normalize(answer)
    return any(normalize(keyword) in normalized for keyword in keywords)


def main() -> None:
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    cache: dict[str, list[dict]] = {}
    if FACTS_CACHE.exists():
        cache = json.loads(FACTS_CACHE.read_text(encoding="utf-8"))

    print("=" * 92)
    print("MemGPT/Letta 风格分层记忆")
    print("=" * 92)
    print(f"对话：{len(CONVERSATION)} 条（含 6 条事实消息 + 7 条噪声）")

    memory = MemGPTMemory()
    total_extracted = 0
    for turn, message in enumerate(CONVERSATION, 1):
        facts = extract_facts(message, cache)
        total_extracted += len(facts)
        memory.write(facts)
        if facts:
            print(f"  turn {turn:>2} 抽取：{[item['fact'] for item in facts]}")
    FACTS_CACHE.write_text(
        json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    memory.build_index()

    print(f"\n抽取事实总数：{total_extracted}")
    print(f"去重/合并后记忆 topics：{list(memory.facts)}")
    print("冲突更新历史：", memory.history)
    print("Core memory（始终在上下文）：")
    print(memory.core_text())

    full_history = "\n".join(CONVERSATION)
    sliding_window = "\n".join(CONVERSATION[-2:])

    strategies = ["No memory", "Sliding window", "Full history", "MemGPT-lite"]
    results: dict[str, dict] = {
        name: {"correct": 0, "context_chars": [], "answers": []}
        for name in strategies
    }

    for item in QUESTIONS:
        query = item["query"]
        recalled = memory.recall(query)
        memgpt_context = "\n".join(
            part for part in [memory.core_text(), *recalled] if part
        )
        contexts = {
            "No memory": "",
            "Sliding window": sliding_window,
            "Full history": full_history,
            "MemGPT-lite": memgpt_context,
        }
        print("\n" + "-" * 92)
        print(f"问题：{query}")
        for name in strategies:
            response = answer_question(query, contexts[name])
            correct = is_correct(response, item["keywords"])
            results[name]["correct"] += int(correct)
            results[name]["context_chars"].append(len(contexts[name]))
            results[name]["answers"].append(response)
            mark = "✓" if correct else "✗"
            print(
                f"  {mark} {name:<15} 上下文={len(contexts[name]):>4}字 "
                f"回答={response[:70].replace(chr(10), ' ')}"
            )

    print("\n" + "=" * 92)
    print("汇总（5 条问题）")
    print("=" * 92)
    print(f"{'策略':<16} {'正确率':>8} {'平均上下文字符':>14}")
    print("-" * 44)
    for name in strategies:
        row = results[name]
        print(
            f"{name:<16} {row['correct'] / len(QUESTIONS):>7.0%} "
            f"{sum(row['context_chars']) / len(row['context_chars']):>14.1f}"
        )

    print(
        "\n说明：\n"
        "1. MemGPT/Letta 把记忆分成 core（常驻）和 archival（外部检索）；\n"
        "2. core 容量有限，旧事实需要检索 archival 才能找回；\n"
        "3. 新事实覆盖同 topic 的旧事实（保留 history 便于审计）；\n"
        "4. 代价是每轮抽取/更新记忆 + 检索时的 embedding 调用；\n"
        "5. 全历史在短对话里最简单，但上下文随轮次线性增长；\n"
        "6. 生产还要做记忆隔离、删除、冲突检测、过期与成本控制。"
    )


if __name__ == "__main__":
    main()
