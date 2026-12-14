"""Lesson 01：查询路由 —— 不是所有问题都值得走同一套检索

四种路由：
- no_retrieval：闲聊、数学、常识，不查知识库
- bm25：精确术语、缩写、公式、产品名
- dense：语义/同义改写、解释原因、开放问答
- hybrid：混合或不确定，默认兜底

本课比较：
1. 规则路由：关键词 + 语义线索，零 LLM 成本
2. LLM 路由：qwen3 输出 JSON，准确率更高但每次都要调用模型
3. Always Hybrid：不路由，全部走混合检索

指标：路由准确率、检索 hit@4、router LLM 调用数、检索 embedding 调用数。

运行：
    uv run python 01_query_routing.py
"""

import json
import re

import numpy as np

from course_utils import build_hybrid_search, chat, parse_json, rrf_fuse
from dense_retrieval import QUERY_INSTRUCTION, build_or_load_index, embed_texts
from rag_common import BM25, load_chunks, load_eval, match_rank, tokenize

ROUTES = ("no_retrieval", "bm25", "dense", "hybrid")

ROUTED_QUERIES = [
    {"query": "你好，你是谁？", "expected": "no_retrieval"},
    {"query": "1+1 等于几？", "expected": "no_retrieval"},
    {"query": "用一句话解释什么是机器学习。", "expected": "no_retrieval"},
    {"query": "BM25 中的 IDF 和 k1、b 分别控制什么？", "expected": "bm25"},
    {"query": "HNSW 和 FAISS 是做什么的？", "expected": "bm25"},
    {
        "query": "Q4_K_M 量化是什么意思？Ollama 在 Apple Silicon 上如何加速？",
        "expected": "bm25",
    },
    {
        "query": "模型产生幻觉的常见原因和缓解办法有哪些？",
        "expected": "dense",
    },
    {"query": "什么时候应该用 RAG，什么时候用微调？", "expected": "dense"},
    {"query": "多 Agent 协作有哪些常见模式和代价？", "expected": "dense"},
    {
        "query": "如何评估 RAG 的检索质量？hit@k 是什么？",
        "expected": "hybrid",
    },
    {
        "query": "给 Agent 文件权限时应该做哪些安全措施？",
        "expected": "hybrid",
    },
    {
        "query": "上下文太长会带来什么问题？截断和摘要各有什么缺点？",
        "expected": "hybrid",
    },
]

EXACT_TERMS = (
    "bm25",
    "idf",
    "k1",
    "hnsw",
    "faiss",
    "q4_k_m",
    "ollama",
    "rrf",
    "mcp",
    "api",
    "json",
)
SEMANTIC_CUES = ("为什么", "如何", "区别", "什么时候", "常见原因", "代价", "优缺点", "怎么")
NO_RETRIEVAL_CUES = ("你好", "你是谁", "1+1", "讲个笑话", "什么是机器学习")


# ---------- 规则路由 ----------
def rule_route(query: str) -> str:
    lower = query.lower()
    if any(cue in lower for cue in NO_RETRIEVAL_CUES):
        return "no_retrieval"
    if any(re.search(rf"\b{re.escape(term)}\b", lower) for term in EXACT_TERMS):
        return "bm25"
    if any(ch.isdigit() for ch in query):
        return "bm25"
    if any(cue in query for cue in SEMANTIC_CUES):
        return "dense"
    return "hybrid"


# ---------- LLM 路由 ----------
ROUTER_SYSTEM = "你是查询路由器，只输出 JSON。 /no_think"


def llm_route(query: str) -> tuple[str, str]:
    prompt = (
        "请为下面的用户问题选择检索路由：\n"
        "- no_retrieval：闲聊、数学、常识，不需要查知识库\n"
        "- bm25：精确术语、缩写、公式、产品名、编号\n"
        "- dense：语义/同义改写、解释原因、开放问答\n"
        "- hybrid：混合或不确定，默认兜底\n\n"
        "判定规则：\n"
        "1. 出现精确术语/缩写/产品名/公式/编号"
        "（如 BM25、HNSW、FAISS、Q4_K_M、Ollama、RRF）优先 bm25；\n"
        "2. 纯语义解释、原因、对比、建议，且没有精确术语，选 dense；\n"
        "3. 问题同时包含精确术语和开放式解释，或多个子问题，选 hybrid；\n"
        "4. 闲聊、数学、常识选 no_retrieval。\n\n"
        "示例：\n"
        '问：BM25 的 k1 控制什么？ -> {"route":"bm25","reason":"精确术语"}\n'
        '问：模型为什么会产生幻觉？ -> {"route":"dense","reason":"语义解释"}\n'
        '问：如何评估 RAG 的检索质量？hit@k 是什么？ -> '
        '{"route":"hybrid","reason":"术语 + 开放式解释"}\n'
        '问：你好 -> {"route":"no_retrieval","reason":"闲聊"}\n\n'
        f"问题：{query}\n\n"
        '只输出 JSON：{"route":"no_retrieval|bm25|dense|hybrid","reason":"一句话"}'
    )
    text = chat(
        [
            {"role": "system", "content": ROUTER_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        max_tokens=120,
    )
    data = parse_json(text)
    if isinstance(data, dict) and data.get("route") in ROUTES:
        return data["route"], str(data.get("reason", ""))
    return rule_route(query), f"解析失败，回退规则：{text[:60]}"


# ---------- 检索器 ----------
def build_rankers(chunks: list[dict], vectors: np.ndarray):
    bm25 = BM25(
        [tokenize(chunk["text"]) + tokenize(chunk["heading"]) for chunk in chunks]
    )
    hybrid_search = build_hybrid_search(chunks, vectors)
    query_vectors = {
        item["query"]: embed_texts([QUERY_INSTRUCTION + item["query"]])[0]
        for item in ROUTED_QUERIES
    }

    def dense_ranked(query: str) -> list[tuple[float, int]]:
        scores = vectors @ query_vectors[query]
        order = np.argsort(-scores)
        return [(float(scores[index]), int(index)) for index in order]

    def bm25_ranked(query: str) -> list[tuple[float, int]]:
        return bm25.top_k(query, len(chunks))

    def hybrid_ranked(query: str) -> list[tuple[float, int]]:
        # 复用缓存 query 向量，避免重复 embedding
        dense = dense_ranked(query)[:20]
        keywords = bm25.top_k(query, 20)
        return rrf_fuse([keywords, dense], limit=len(chunks))

    return {
        "bm25": bm25_ranked,
        "dense": dense_ranked,
        "hybrid": hybrid_ranked,
    }, hybrid_search


# ---------- 评测 ----------
def evaluate_routes(
    router_name: str,
    predictions: list[str],
    rankers: dict,
    chunks: list[dict],
    eval_by_query: dict[str, dict],
    router_calls: int,
) -> dict:
    correct = sum(
        prediction == item["expected"]
        for prediction, item in zip(predictions, ROUTED_QUERIES)
    )
    hit4 = 0
    retrieval_queries = 0
    embedding_calls = 0
    failures = []

    for prediction, item in zip(predictions, ROUTED_QUERIES):
        expected = item["expected"]
        if expected == "no_retrieval":
            continue
        retrieval_queries += 1
        query = item["query"]

        if prediction == "no_retrieval":
            hit4 += 0
            failures.append((query, prediction, None))
            continue

        if prediction in ("dense", "hybrid"):
            embedding_calls += 1

        ranked = rankers[prediction](query)
        rank = match_rank(ranked, chunks, eval_by_query[query])
        hit4 += rank is not None and rank <= 4
        if rank is None or rank > 4:
            failures.append((query, prediction, rank))

    return {
        "name": router_name,
        "accuracy": correct / len(ROUTED_QUERIES),
        "hit4": hit4 / retrieval_queries,
        "router_calls": router_calls,
        "embedding_calls": embedding_calls,
        "failures": failures,
    }


def always_hybrid(
    rankers: dict,
    chunks: list[dict],
    eval_by_query: dict[str, dict],
) -> dict:
    hit4 = 0
    retrieval_queries = 0
    for item in ROUTED_QUERIES:
        if item["expected"] == "no_retrieval":
            continue
        retrieval_queries += 1
        ranked = rankers["hybrid"](item["query"])
        rank = match_rank(ranked, chunks, eval_by_query[item["query"]])
        hit4 += rank is not None and rank <= 4
    return {
        "name": "Always Hybrid",
        "accuracy": None,
        "hit4": hit4 / retrieval_queries,
        "router_calls": 0,
        "embedding_calls": len(ROUTED_QUERIES),
        "failures": [],
    }


def main() -> None:
    chunks = load_chunks()
    vectors = build_or_load_index(chunks)
    eval_set = load_eval()
    eval_by_query = {item["query"]: item for item in eval_set}
    rankers, _ = build_rankers(chunks, vectors)

    print("=" * 88)
    print("路由标注（12 条）")
    print("=" * 88)
    for item in ROUTED_QUERIES:
        print(f"  {item['expected']:<12} {item['query']}")

    rule_predictions = [rule_route(item["query"]) for item in ROUTED_QUERIES]

    print("\nLLM 路由中...")
    llm_predictions = []
    llm_reasons = []
    for index, item in enumerate(ROUTED_QUERIES, 1):
        route, reason = llm_route(item["query"])
        llm_predictions.append(route)
        llm_reasons.append(reason)
        if index % 4 == 0 or index == len(ROUTED_QUERIES):
            print(f"  已处理 {index}/{len(ROUTED_QUERIES)}")

    results = [
        always_hybrid(rankers, chunks, eval_by_query),
        evaluate_routes(
            "规则路由", rule_predictions, rankers, chunks, eval_by_query, 0
        ),
        evaluate_routes(
            "LLM 路由", llm_predictions, rankers, chunks, eval_by_query,
            len(ROUTED_QUERIES),
        ),
    ]

    print("\n" + "=" * 88)
    print("路由对比")
    print("=" * 88)
    print(
        f"{'策略':<14} {'路由准确率':>10} {'hit@4':>8} "
        f"{'router LLM':>10} {'检索 embedding':>14}"
    )
    print("-" * 66)
    for row in results:
        accuracy = "—" if row["accuracy"] is None else f"{row['accuracy']:.1%}"
        print(
            f"{row['name']:<14} {accuracy:>10} {row['hit4']:>7.1%} "
            f"{row['router_calls']:>10} {row['embedding_calls']:>14}"
        )

    print("\n逐条路由（规则 / LLM）：")
    for item, rule_prediction, llm_prediction, reason in zip(
        ROUTED_QUERIES, rule_predictions, llm_predictions, llm_reasons
    ):
        mark = "✓" if llm_prediction == item["expected"] else "✗"
        print(
            f"  {mark} 期望={item['expected']:<12} "
            f"规则={rule_prediction:<12} LLM={llm_prediction:<12} "
            f"{item['query']}"
        )
        if mark == "✗":
            print(f"      LLM 理由：{reason}")

    print("\n规则路由失败样本：")
    for item, prediction in zip(ROUTED_QUERIES, rule_predictions):
        if prediction != item["expected"]:
            print(
                f"  - 期望 {item['expected']}，规则给 {prediction}：{item['query']}"
            )

    print(
        "\n说明：\n"
        "1. 路由的目标不是让所有查询都走最强检索，而是在质量损失可接受时省成本；\n"
        "2. 本课标注上规则路由 91.7%，LLM 路由只有 66.7%——"
        "不要假设 LLM 一定优于规则；\n"
        "3. LLM 容易把“术语 + 解释”都归为 hybrid，"
        "也会把领域安全问题误判成常识；\n"
        "4. LLM 路由每条查询多一次模型调用，本课中没有换来质量提升；\n"
        "5. 生产应先用标注集比较规则/LLM/分类器，"
        "再考虑“规则优先 + LLM 兜底 + 置信度阈值”，并记录路由决策用于回放；\n"
        "6. 表中的 embedding 调用按路由决策估算；"
        "脚本为评测方便预计算了全部查询向量。"
    )


if __name__ == "__main__":
    main()
