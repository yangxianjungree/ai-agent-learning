"""Lesson 12：长期记忆 —— 跨轮次记住用户事实

对比三种策略回答追问：
1. No memory：只给当前问题
2. Full history：把全部历史用户消息塞进 prompt
3. Long-term memory：把历史存成记忆向量，按问题召回 top-k

另外验证：
- 用户隔离：user-a 搜不到 user-b 的记忆
- 删除：delete_user 后该用户记忆不可召回

运行：
    uv run python 12_long_term_memory.py
"""

from dataclasses import dataclass

from course_utils import chat
from dense_retrieval import embed_texts

HISTORY = [
    "我叫小明，我在做一个 RAG 知识库项目，预算 10 万元。",
    "我们团队有 3 个人，主要是后端和算法。",
    "我比较喜欢用 BM25 做关键词检索，因为可解释。",
]

QUESTIONS = [
    {
        "query": "我之前说的预算和团队人数是多少？",
        "keywords": ["10万", "3人"],
    },
    {
        "query": "你还记得我在做什么项目吗？",
        "keywords": ["RAG"],
    },
    {
        "query": "我倾向哪种检索方式？",
        "keywords": ["BM25"],
    },
]

SYSTEM = "你是对话助手，只根据提供的记忆或历史回答。 /no_think"


@dataclass
class MemoryItem:
    item_id: int
    user_id: str
    text: str
    vector: object
    importance: float = 0.5


class LongTermMemory:
    def __init__(self):
        self.items: list[MemoryItem] = []
        self.counter = 0

    def add(self, user_id: str, text: str, importance: float = 0.5) -> int:
        self.counter += 1
        vector = embed_texts([text])[0]
        self.items.append(
            MemoryItem(
                item_id=self.counter,
                user_id=user_id,
                text=text,
                vector=vector,
                importance=importance,
            )
        )
        return self.counter

    def search(self, user_id: str, query: str, k: int = 2) -> list[MemoryItem]:
        candidates = [
            item for item in self.items if item.user_id == user_id
        ]
        if not candidates:
            return []
        query_vector = embed_texts([query])[0]
        scored = []
        for item in candidates:
            similarity = float(item.vector @ query_vector)
            score = 0.9 * similarity + 0.1 * item.importance
            scored.append((score, item))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in scored[:k]]

    def delete_user(self, user_id: str) -> int:
        before = len(self.items)
        self.items = [
            item for item in self.items if item.user_id != user_id
        ]
        return before - len(self.items)


def normalize(text: str) -> str:
    return text.replace(" ", "").lower()


def keyword_hit(answer: str, keywords: list[str]) -> float:
    normalized = normalize(answer)
    return sum(
        normalize(keyword) in normalized for keyword in keywords
    ) / len(keywords)


def answer_question(query: str, context: str) -> str:
    if context:
        content = f"相关记忆：\n{context}\n\n问题：{query}\n请简洁回答。"
    else:
        content = f"问题：{query}\n请简洁回答。"
    return chat(
        [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": content},
        ],
        temperature=0.0,
        max_tokens=160,
    )


def main() -> None:
    memory = LongTermMemory()
    for turn in HISTORY:
        memory.add("user-a", turn)

    print("=" * 84)
    print("长期记忆实验")
    print("=" * 84)
    print("历史用户消息：")
    for turn in HISTORY:
        print(f"  - {turn}")

    strategies = ["No memory", "Full history", "Long-term memory"]
    results = {name: [] for name in strategies}
    context_chars = {name: [] for name in strategies}
    memory_counts = {name: [] for name in strategies}

    for question in QUESTIONS:
        query = question["query"]
        keywords = question["keywords"]
        retrieved = memory.search("user-a", query, k=2)
        contexts = {
            "No memory": "",
            "Full history": "\n".join(HISTORY),
            "Long-term memory": "\n".join(item.text for item in retrieved),
        }
        memory_counts["No memory"].append(0)
        memory_counts["Full history"].append(len(HISTORY))
        memory_counts["Long-term memory"].append(len(retrieved))

        print(f"\n问题：{query}")
        print(
            "  召回记忆：",
            [item.text for item in retrieved],
        )
        for name in strategies:
            context = contexts[name]
            answer = answer_question(query, context)
            coverage = keyword_hit(answer, keywords)
            results[name].append(coverage)
            context_chars[name].append(len(context))
            print(
                f"  {name:<18} 覆盖={coverage:>4.0%}  "
                f"上下文={len(context):>3}字  回答={answer[:90]}"
            )

    print("\n" + "=" * 84)
    print("汇总")
    print("=" * 84)
    print(
        f"{'策略':<18} {'答案正确率':>10} {'平均上下文字符':>14} "
        f"{'平均记忆条数':>12}"
    )
    print("-" * 60)
    for name in strategies:
        correctness = sum(score >= 1.0 for score in results[name]) / len(
            results[name]
        )
        avg_chars = sum(context_chars[name]) / len(context_chars[name])
        avg_memories = sum(memory_counts[name]) / len(memory_counts[name])
        print(
            f"{name:<18} {correctness:>9.0%} {avg_chars:>14.1f} "
            f"{avg_memories:>12.1f}"
        )

    print("\n用户隔离与删除：")
    memory.add("user-b", "我叫小红，预算 20 万元，团队 5 个人。")
    user_a = memory.search("user-a", "预算和团队", k=5)
    user_b = memory.search("user-b", "预算和团队", k=5)
    print("  user-a 召回：", [item.text for item in user_a])
    print("  user-b 召回：", [item.text for item in user_b])
    print(
        "  user-a 不含 user-b 记忆：",
        all(item.user_id == "user-a" for item in user_a),
    )
    deleted = memory.delete_user("user-a")
    after_delete = memory.search("user-a", "预算", k=5)
    print(f"  删除 user-a：{deleted} 条；删除后召回={after_delete}")
    print(
        "  user-b 仍保留：",
        len(memory.search("user-b", "预算", k=5)) > 0,
    )

    print(
        "\n说明：\n"
        "1. 长期记忆把历史转成可检索条目，避免把全部历史塞进 prompt；\n"
        "2. 全历史在短对话里更准，但 token 成本随轮次线性增长；\n"
        "3. 记忆召回要靠 embedding + 重要性/时间衰减，可能漏掉相关条目；\n"
        "4. 记忆必须按 user 隔离，并支持删除；\n"
        "5. 生产需要记忆抽取、去重、更新、TTL、加密和审计。"
    )


if __name__ == "__main__":
    main()
