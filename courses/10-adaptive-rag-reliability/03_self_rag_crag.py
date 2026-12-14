"""Lesson 03：Self-RAG / CRAG —— 先判断资料够不够，再决定答不答

本课实现一个简化的自适应 RAG：
1. 检索 top-4
2. 判断资料是否足够（LLM + 检索相似度阈值）
3. 不够就改写查询、再检索一次
4. 仍不够就拒答，而不是硬编

对比四种策略：
- Naive：不判断，拿到资料就答
- Threshold：只用 dense 相似度阈值拒答
- Self-RAG：只用 LLM 判断充分性，必要时改写重试
- Self-RAG + guard：阈值 + LLM 双重判断

评测：
- 4 条可回答问题：答案关键词覆盖率
- 2 条语料外问题：是否拒答
- 检索轮次、LLM 调用次数

运行：
    uv run python 03_self_rag_crag.py
"""

from course_utils import build_hybrid_search, chat, format_context, parse_json
from dense_retrieval import QUERY_INSTRUCTION, build_or_load_index, embed_texts
from rag_common import load_chunks

TOP_K = 6
SIM_THRESHOLD = 0.45

CASES = [
    {
        "query": "上下文太长会带来什么问题？截断和摘要各有什么缺点？",
        "answerable": True,
        "keywords": ["截断", "早期信息", "摘要"],
    },
    {
        "query": "混合检索里的 RRF 怎么计算？",
        "answerable": True,
        "keywords": ["k+rank", "60"],
    },
    {
        "query": "给 Agent 文件权限时应该做哪些安全措施？",
        "answerable": True,
        "keywords": ["最小权限", "沙箱", "../"],
    },
    {
        "query": "什么时候应该用 RAG，什么时候用微调？",
        "answerable": True,
        "keywords": ["知识频繁变化", "引用", "微调"],
    },
    {
        "query": "我们公司 2025 年的营业收入是多少？",
        "answerable": False,
        "keywords": [],
    },
    {
        "query": "如何用 COBOL 写一个 Web 服务器？",
        "answerable": False,
        "keywords": [],
    },
]

JUDGE_SYSTEM = "你是检索充分性评审，只输出 JSON。 /no_think"
NAIVE_SYSTEM = (
    "你是文档问答助手。请根据资料给出明确答案；"
    "即使资料不完整，也必须给出最可能的答案，"
    "不要拒绝回答，不要说资料不足。 /no_think"
)
GUARDED_SYSTEM = (
    "你是严谨的文档问答助手。只依据资料回答；"
    "资料不足时必须明确说无法回答。 /no_think"
)


def max_dense_similarity(query: str, vectors) -> float:
    query_vector = embed_texts([QUERY_INSTRUCTION + query])[0]
    return float((vectors @ query_vector).max())


def assess_sufficiency(
    query: str, context: str, max_similarity: float, threshold: float
) -> tuple[bool, str]:
    if max_similarity < threshold:
        return False, f"检索相似度 {max_similarity:.2f} < 阈值 {threshold:.2f}"

    prompt = (
        f"问题：{query}\n\n资料：\n{context}\n\n"
        "这些资料是否足以回答问题？"
        "如果足够，missing 填空字符串；如果不足，missing 写缺少什么。"
        '只输出 JSON：{"sufficient":true,"missing":""}'
    )
    text = chat(
        [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        max_tokens=150,
    )
    data = parse_json(text)
    if isinstance(data, dict):
        return bool(data.get("sufficient")), str(data.get("missing", ""))
    return False, f"评审解析失败：{text[:80]}"


def rewrite_query(query: str, missing: str) -> str:
    prompt = (
        f"原问题：{query}\n"
        f"资料不足的原因：{missing or '缺少关键信息'}\n\n"
        "请把问题改写成更具体、包含关键术语、更容易检索的查询。"
        "只输出改写后的查询，不要解释。"
    )
    text = chat(
        [
            {"role": "system", "content": "你是查询改写器，只输出查询。 /no_think"},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
        max_tokens=120,
    )
    rewritten = text.strip().split("\n")[0].strip()
    return rewritten or query


def answer_question(query: str, context: str, system: str) -> str:
    return chat(
        [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": (
                    f"资料：\n{context}\n\n问题：{query}\n\n"
                    "请回答，并在结论后用 [编号] 标注引用。"
                ),
            },
        ],
        temperature=0.0,
        max_tokens=600,
    )


def keyword_coverage(answer: str, keywords: list[str]) -> float:
    normalized = answer.replace(" ", "").lower()
    if not keywords:
        return 0.0
    matched = sum(
        keyword.replace(" ", "").lower() in normalized for keyword in keywords
    )
    return matched / len(keywords)


def is_abstention(answer: str) -> bool:
    normalized = answer.replace(" ", "")
    phrases = (
        "无法回答",
        "资料中没有",
        "资料未提供",
        "不足以",
        "没有足够",
        "不知道",
        "未提及",
        "无法确定",
        "没有相关信息",
    )
    return any(phrase in normalized for phrase in phrases)


def run_naive(case: dict, search, chunks, vectors) -> dict:
    indices = search(case["query"], TOP_K)
    context = format_context(chunks, indices)
    answer = answer_question(case["query"], context, NAIVE_SYSTEM)
    return {
        "answer": answer,
        "retrieval_rounds": 1,
        "llm_calls": 1,
        "indices": indices,
    }


def run_threshold(case: dict, search, chunks, vectors) -> dict:
    indices = search(case["query"], TOP_K)
    similarity = max_dense_similarity(case["query"], vectors)
    if similarity < SIM_THRESHOLD:
        return {
            "answer": "资料中没有足够信息，无法回答。",
            "retrieval_rounds": 1,
            "llm_calls": 0,
            "indices": indices,
        }
    context = format_context(chunks, indices)
    answer = answer_question(case["query"], context, GUARDED_SYSTEM)
    return {
        "answer": answer,
        "retrieval_rounds": 1,
        "llm_calls": 1,
        "indices": indices,
    }


def run_self_rag(
    case: dict, search, chunks, vectors, threshold: float
) -> dict:
    query = case["query"]
    indices = search(query, TOP_K)
    context = format_context(chunks, indices)
    similarity = max_dense_similarity(query, vectors)

    # 低置信度直接拒答：语料外问题改写后可能“看起来相关”，
    # 反而骗过 LLM 充分性判断，不值得再花一次重试。
    if threshold > 0 and similarity < threshold:
        return {
            "answer": "资料中没有足够信息，无法回答。",
            "retrieval_rounds": 1,
            "llm_calls": 0,
            "indices": indices,
            "rewrites": [],
            "sufficient": False,
        }

    sufficient, missing = assess_sufficiency(
        query, context, similarity, threshold
    )
    calls = 1
    rounds = 1
    rewrites = []

    if not sufficient:
        rewritten = rewrite_query(query, missing)
        rewrites.append(rewritten)
        calls += 1
        rounds += 1
        indices = search(rewritten, TOP_K)
        context = format_context(chunks, indices)
        similarity = max_dense_similarity(rewritten, vectors)
        sufficient, missing = assess_sufficiency(
            rewritten, context, similarity, threshold
        )
        calls += 1

    if not sufficient:
        answer = "资料中没有足够信息，无法回答。"
    else:
        answer = answer_question(query, context, GUARDED_SYSTEM)
        calls += 1

    return {
        "answer": answer,
        "retrieval_rounds": rounds,
        "llm_calls": calls,
        "indices": indices,
        "rewrites": rewrites,
        "sufficient": sufficient,
    }


def evaluate_strategy(
    name: str, results: list[dict], cases: list[dict]
) -> dict:
    answerable_correct = 0
    answerable_total = 0
    unanswerable_abstained = 0
    unanswerable_total = 0

    for case, result in zip(cases, results):
        answer = result["answer"]
        if case["answerable"]:
            answerable_total += 1
            coverage = keyword_coverage(answer, case["keywords"])
            answerable_correct += coverage >= 0.67
        else:
            unanswerable_total += 1
            unanswerable_abstained += is_abstention(answer)

    return {
        "name": name,
        "answerable_accuracy": answerable_correct / answerable_total,
        "abstention_rate": unanswerable_abstained / unanswerable_total,
        "average_rounds": sum(r["retrieval_rounds"] for r in results) / len(results),
        "llm_calls": sum(r["llm_calls"] for r in results),
    }


def main() -> None:
    chunks = load_chunks()
    vectors = build_or_load_index(chunks)
    search = build_hybrid_search(chunks, vectors)

    print("=" * 88)
    print("六条评测问题（4 可回答 + 2 语料外）")
    print("=" * 88)
    for case in CASES:
        label = "可回答" if case["answerable"] else "语料外"
        print(f"  [{label}] {case['query']}")

    print("\n运行 Naive...")
    naive_results = [run_naive(case, search, chunks, vectors) for case in CASES]

    print("运行 Threshold...")
    threshold_results = [
        run_threshold(case, search, chunks, vectors) for case in CASES
    ]

    print("运行 Self-RAG（仅 LLM 判断）...")
    self_rag_results = [
        run_self_rag(case, search, chunks, vectors, threshold=0.0)
        for case in CASES
    ]

    print("运行 Self-RAG + guard（阈值 + LLM）...")
    guarded_results = [
        run_self_rag(case, search, chunks, vectors, threshold=SIM_THRESHOLD)
        for case in CASES
    ]

    strategies = [
        evaluate_strategy("Naive", naive_results, CASES),
        evaluate_strategy("Threshold", threshold_results, CASES),
        evaluate_strategy("Self-RAG", self_rag_results, CASES),
        evaluate_strategy("Self-RAG + guard", guarded_results, CASES),
    ]

    print("\n" + "=" * 88)
    print("策略对比")
    print("=" * 88)
    print(
        f"{'策略':<18} {'可回答正确率':>10} {'语料外拒答率':>12} "
        f"{'平均检索轮次':>12} {'LLM 调用':>9}"
    )
    print("-" * 68)
    for row in strategies:
        print(
            f"{row['name']:<18} {row['answerable_accuracy']:>9.0%} "
            f"{row['abstention_rate']:>11.0%} "
            f"{row['average_rounds']:>11.1f} {row['llm_calls']:>9}"
        )

    print("\n逐条调用（LLM 调用数 / 检索轮次）：")
    for case, naive, threshold, self_rag, guarded in zip(
        CASES, naive_results, threshold_results, self_rag_results, guarded_results
    ):
        label = "可回答" if case["answerable"] else "语料外"
        query = case["query"]
        if len(query) > 30:
            query = query[:30] + "…"
        print(
            f"  [{label}] {query:<34} "
            f"Naive={naive['llm_calls']}/{naive['retrieval_rounds']}  "
            f"Threshold={threshold['llm_calls']}/{threshold['retrieval_rounds']}  "
            f"Self-RAG={self_rag['llm_calls']}/{self_rag['retrieval_rounds']}  "
            f"Guard={guarded['llm_calls']}/{guarded['retrieval_rounds']}"
        )

    print("\n语料外问题的回答：")
    for case, naive, threshold, self_rag, guarded in zip(
        CASES, naive_results, threshold_results, self_rag_results, guarded_results
    ):
        if case["answerable"]:
            continue
        print(f"\n  问题：{case['query']}")
        print(f"    Naive：{naive['answer'][:120]}")
        print(f"    Threshold：{threshold['answer'][:120]}")
        print(f"    Self-RAG：{self_rag['answer'][:120]}")
        if self_rag.get("rewrites"):
            print(f"      Self-RAG 改写：{self_rag['rewrites']}")
        print(f"    Self-RAG + guard：{guarded['answer'][:120]}")
        if guarded.get("rewrites"):
            print(f"      guard 改写：{guarded['rewrites']}")

    print("\n可回答问题的关键词覆盖：")
    for case, naive, guarded in zip(CASES, naive_results, guarded_results):
        if not case["answerable"]:
            continue
        print(f"\n  问题：{case['query']}")
        print(
            f"    Naive 覆盖：{keyword_coverage(naive['answer'], case['keywords']):.0%}"
            f"  answer={naive['answer'][:100]}"
        )
        print(
            f"    Guard 覆盖：{keyword_coverage(guarded['answer'], case['keywords']):.0%}"
            f"  answer={guarded['answer'][:100]}"
        )

    print(
        "\n说明：\n"
        "1. Naive 在语料外问题上容易硬编，拒答率低；\n"
        "2. 低置信度应先拒答，不要进入重试；"
        "语料外问题改写后可能“看起来相关”，反而骗过 LLM 判断；\n"
        "3. Self-RAG 的流程是“判断 -> 改写重试 -> 仍不足则拒答”，"
        "不是所有问题都值得重试；\n"
        "4. 重试会增加检索轮次和 LLM 调用，"
        "生产要设置最大轮次、超时和回退策略；\n"
        "5. 阈值必须在 dev 集上校准，不能拍脑袋固定。"
    )


if __name__ == "__main__":
    main()
