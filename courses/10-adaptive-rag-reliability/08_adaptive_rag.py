"""Lesson 08：Adaptive-RAG —— 按问题复杂度选择检索策略

三类查询：
- A no_retrieval：闲聊、数学、常识，不查知识库
- B single_step：一次 Hybrid 检索足够
- C multi_step：需要拆成多个子问题、多来源检索

本课比较：
1. 规则分类器（零 LLM 成本）
2. LLM 分类器（qwen3 输出 JSON）
3. Always single（所有问题都走一次检索）

指标：
- 分类准确率
- 需要来源的查询的覆盖率
- 平均检索次数、平均 LLM 调用次数

运行：
    uv run python 08_adaptive_rag.py
"""

import json

from course_utils import build_hybrid_search, chat, parse_json, source_coverage
from dense_retrieval import build_or_load_index
from rag_common import BASE_DIR, load_chunks

WORKSPACE = BASE_DIR / "workspace" / "lesson08"
DECOMP_CACHE = WORKSPACE / "decompositions.json"

SINGLE_K = 4
SUB_K = 3
MERGED_K = 6

QUERIES = [
    # A: no_retrieval
    {"query": "你好，你是谁？", "label": "A", "sources": []},
    {"query": "1+1 等于几？", "label": "A", "sources": []},
    {"query": "用一句话解释什么是机器学习。", "label": "A", "sources": []},
    {"query": "讲个笑话吧。", "label": "A", "sources": []},
    # B: single_step
    {
        "query": "混合检索里的 RRF 怎么计算？",
        "label": "B",
        "sources": ["09-hybrid-search.md"],
    },
    {
        "query": "给 Agent 文件权限时应该做哪些安全措施？",
        "label": "B",
        "sources": ["14-safety.md"],
    },
    {
        "query": "模型产生幻觉的常见原因和缓解办法有哪些？",
        "label": "B",
        "sources": ["11-hallucination.md"],
    },
    {
        "query": "MCP 的核心概念和价值是什么？",
        "label": "B",
        "sources": ["12-mcp.md"],
    },
    {
        "query": "多 Agent 协作有哪些常见模式和代价？",
        "label": "B",
        "sources": ["13-multi-agent.md"],
    },
    {
        "query": "什么时候应该用 RAG，什么时候用微调？",
        "label": "B",
        "sources": ["16-fine-tuning-vs-rag.md"],
    },
    # C: multi_step
    {
        "query": (
            "我想比较 BM25 和向量检索的优缺点，并了解混合检索如何用 RRF "
            "结合两者，最后给出适合中文知识库的选型建议。"
        ),
        "label": "C",
        "sources": ["06-embeddings.md", "07-bm25.md", "09-hybrid-search.md"],
    },
    {
        "query": (
            "如果上下文窗口超限，截断、摘要和 RAG 各有什么优缺点？"
            "在 Agent 长对话场景下应该如何组合？"
        ),
        "label": "C",
        "sources": [
            "03-context-management.md",
            "04-rag-intro.md",
            "05-chunking.md",
        ],
    },
    {
        "query": (
            "MCP 如何标准化工具调用？在给 Agent 文件权限时，"
            "MCP 的权限控制和安全沙箱如何配合？"
        ),
        "label": "C",
        "sources": ["02-tool-calling.md", "12-mcp.md", "14-safety.md"],
    },
    {
        "query": (
            "混合检索里的 RRF 和重排序分别解决什么问题？"
            "它们和 BM25、向量检索的关系是什么？"
        ),
        "label": "C",
        "sources": ["06-embeddings.md", "07-bm25.md", "09-hybrid-search.md"],
    },
    {
        "query": (
            "本地部署 qwen3 时，量化、上下文长度和向量索引"
            "分别如何影响成本和延迟？"
        ),
        "label": "C",
        "sources": [
            "15-local-models.md",
            "03-context-management.md",
            "08-vector-index.md",
        ],
    },
]

NO_RETRIEVAL_CUES = ("你好", "你是谁", "1+1", "讲个笑话", "什么是机器学习")
MULTI_CUES = (
    "比较",
    "结合",
    "最后",
    "各有什么",
    "分别",
    "组合",
    "如何配合",
    "关系",
    "它们和",
    "以及",
    "各自",
)

DECOMPOSE_SYSTEM = "你是查询分解器，只输出 JSON 数组。 /no_think"
CLASSIFY_SYSTEM = "你是查询复杂度分类器，只输出 JSON。 /no_think"


def rule_classify(query: str) -> str:
    if any(cue in query for cue in NO_RETRIEVAL_CUES):
        return "A"
    if any(cue in query for cue in MULTI_CUES):
        return "C"
    return "B"


def llm_classify(query: str) -> tuple[str, str]:
    prompt = (
        "请判断下面问题的检索复杂度：\n"
        "- A no_retrieval：闲聊、数学、常识，不需要查知识库\n"
        "- B single_step：一个事实/概念问题，一次检索足够\n"
        "- C multi_step：需要比较、组合、多个子问题或多个来源\n"
        "注意：问同一主题的多个原因/措施/模式，一次检索就能覆盖，算 B；"
        "只有需要跨多个主题或多个独立子问题组合才选 C。\n\n"
        "示例：\n"
        '问：你好 -> {"complexity":"A","reason":"闲聊"}\n'
        '问：BM25 的 k1 控制什么？ -> {"complexity":"B","reason":"单点事实"}\n'
        '问：模型产生幻觉的常见原因和缓解办法 -> '
        '{"complexity":"B","reason":"同一主题一次检索可覆盖"}\n'
        '问：给 Agent 文件权限的安全措施 -> '
        '{"complexity":"B","reason":"同一主题一次检索可覆盖"}\n'
        '问：比较 BM25 和 Dense 并说明如何结合 -> '
        '{"complexity":"C","reason":"比较 + 组合"}\n\n'
        f"问题：{query}\n\n"
        '只输出 JSON：{"complexity":"A|B|C","reason":"一句话"}'
    )
    text = chat(
        [
            {"role": "system", "content": CLASSIFY_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        max_tokens=120,
    )
    data = parse_json(text)
    if isinstance(data, dict) and data.get("complexity") in ("A", "B", "C"):
        return data["complexity"], str(data.get("reason", ""))
    return rule_classify(query), f"解析失败，回退规则：{text[:60]}"


def load_decompositions() -> dict[str, list[str]]:
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    if DECOMP_CACHE.exists():
        return json.loads(DECOMP_CACHE.read_text(encoding="utf-8"))
    return {}


def decompose(query: str, cache: dict[str, list[str]]) -> list[str]:
    if query in cache:
        return cache[query]

    prompt = (
        "请把下面的多跳问题拆成 2-3 个可以独立检索的子问题。"
        "只输出 JSON 字符串数组。\n\n"
        f"问题：{query}"
    )
    text = chat(
        [
            {"role": "system", "content": DECOMPOSE_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
        max_tokens=250,
    )
    data = parse_json(text)
    if isinstance(data, list):
        sub_queries = []
        for item in data:
            if isinstance(item, dict):
                value = (
                    item.get("question")
                    or item.get("query")
                    or next(iter(item.values()), "")
                )
            else:
                value = item
            value = str(value).strip()
            if value:
                sub_queries.append(value)
        if sub_queries:
            cache[query] = sub_queries[:3]
            return cache[query]
    cache[query] = [query]
    return cache[query]


def merge_indices(index_lists: list[list[int]], limit: int) -> list[int]:
    merged = []
    seen = set()
    for indices in index_lists:
        for index in indices:
            if index in seen:
                continue
            seen.add(index)
            merged.append(index)
            if len(merged) >= limit:
                return merged
    return merged


def main() -> None:
    chunks = load_chunks()
    vectors = build_or_load_index(chunks)
    search = build_hybrid_search(chunks, vectors)
    decomposition_cache = load_decompositions()

    print("=" * 88)
    print("标注查询（A=不检索 / B=单步 / C=多步）")
    print("=" * 88)
    for item in QUERIES:
        print(f"  [{item['label']}] {item['query']}")

    print("\nLLM 分类中...")
    llm_predictions = []
    llm_reasons = []
    for index, item in enumerate(QUERIES, 1):
        predicted, reason = llm_classify(item["query"])
        llm_predictions.append(predicted)
        llm_reasons.append(reason)
        if index % 5 == 0 or index == len(QUERIES):
            print(f"  已处理 {index}/{len(QUERIES)}")

    def run_plan(predictions: list[str], classifier_name: str) -> dict:
        coverage_values = []
        retrieval_calls = 0
        decomposition_calls = 0
        rows = []

        for item, predicted in zip(QUERIES, predictions):
            query = item["query"]
            expected = set(item["sources"])
            indices: list[int] = []
            sub_queries: list[str] = []

            if predicted == "A":
                pass
            elif predicted == "B":
                indices = search(query, SINGLE_K)
                retrieval_calls += 1
            else:
                sub_queries = decompose(query, decomposition_cache)
                decomposition_calls += 1
                index_lists = [search(sub_query, SUB_K) for sub_query in sub_queries]
                retrieval_calls += len(sub_queries)
                indices = merge_indices(index_lists, MERGED_K)

            coverage = (
                source_coverage(indices, chunks, expected) if expected else None
            )
            if coverage is not None:
                coverage_values.append(coverage)
            rows.append(
                {
                    "query": query,
                    "label": item["label"],
                    "predicted": predicted,
                    "coverage": coverage,
                    "indices": indices,
                    "sub_queries": sub_queries,
                }
            )

        accuracy = sum(
            row["predicted"] == row["label"] for row in rows
        ) / len(rows)
        return {
            "name": classifier_name,
            "accuracy": accuracy,
            "coverage": sum(coverage_values) / len(coverage_values),
            "average_retrieval_calls": retrieval_calls / len(rows),
            "average_llm_calls": (
                decomposition_calls
                + (len(rows) if classifier_name == "LLM 分类器" else 0)
            )
            / len(rows),
            "rows": rows,
        }

    rule_predictions = [rule_classify(item["query"]) for item in QUERIES]
    rule_results = run_plan(rule_predictions, "规则分类器")
    llm_results = run_plan(llm_predictions, "LLM 分类器")

    # Always single baseline: 所有查询都做一次检索
    always_coverage = []
    for item in QUERIES:
        if not item["sources"]:
            continue
        indices = search(item["query"], SINGLE_K)
        always_coverage.append(
            source_coverage(indices, chunks, set(item["sources"]))
        )
    always_single = {
        "name": "Always single",
        "accuracy": None,
        "coverage": sum(always_coverage) / len(always_coverage),
        "average_retrieval_calls": 1.0,
        "average_llm_calls": 0.0,
    }

    print("\n" + "=" * 88)
    print("策略对比")
    print("=" * 88)
    print(
        f"{'策略':<18} {'分类准确率':>10} {'覆盖率':>8} "
        f"{'平均检索次数':>12} {'平均 LLM 调用':>13}"
    )
    print("-" * 70)
    for result in (always_single, rule_results, llm_results):
        accuracy = (
            "—" if result["accuracy"] is None else f"{result['accuracy']:.1%}"
        )
        print(
            f"{result['name']:<18} {accuracy:>10} "
            f"{result['coverage']:>7.1%} "
            f"{result['average_retrieval_calls']:>12.2f} "
            f"{result['average_llm_calls']:>13.2f}"
        )

    print("\n逐条分类：")
    for item, rule_pred, llm_pred, reason in zip(
        QUERIES, rule_predictions, llm_predictions, llm_reasons
    ):
        mark = "✓" if llm_pred == item["label"] else "✗"
        print(
            f"  {mark} 标签={item['label']} 规则={rule_pred} LLM={llm_pred} "
            f"{item['query'][:46]}"
        )
        if mark == "✗":
            print(f"      LLM 理由：{reason}")

    print("\n多步查询检索明细（Rule 计划）：")
    for row in rule_results["rows"]:
        if row["label"] != "C":
            continue
        print(f"\n  {row['query']}")
        print(f"    预测={row['predicted']} 子问题={row['sub_queries']}")
        print(f"    覆盖率={row['coverage']:.0%}")

    DECOMP_CACHE.write_text(
        json.dumps(decomposition_cache, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(
        "\n说明：\n"
        "1. Adaptive-RAG 的核心是“按复杂度选检索策略”，不是所有问题都走同一条路；\n"
        "2. 规则分类器在本课标注上很稳，LLM 分类器可能把单步问题误判成多步；\n"
        "3. 多步分解会增加检索次数和 LLM 调用；本小语料上覆盖率不一定提升；\n"
        "4. 没有检索的 A 类能省成本，但分类错误会导致该查的没查；\n"
        "5. 生产要按业务成本/质量目标校准分类阈值，并保留回退策略。"
    )


if __name__ == "__main__":
    main()
