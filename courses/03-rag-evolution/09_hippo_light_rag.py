"""Lesson 09：HippoRAG-lite 与 LightRAG-lite

GraphRAG 的两种后继思路：
1. HippoRAG：实体知识图 + 个性化 PageRank（PPR），把查询实体传播到相关文档，
   模拟“联想记忆”——适合多跳、跨文档关系问题。
2. LightRAG：对查询抽取 low-level（具体实体/术语）与 high-level（抽象主题）关键词，
   分别做局部（实体/关系）与全局（主题/文档）检索，再融合。

本课是 **lite 实现**：
- 复用 Lesson 02 已抽取的三元组（没有缓存时会重新抽取）
- 不用 LLM 生成社区摘要；LightRAG 的关键词抽取用 qwen3 并缓存
- 在 5 条多跳查询上比较 Dense / HippoRAG-lite / LightRAG-lite 的来源覆盖率

运行：
    uv run python 09_hippo_light_rag.py
"""

import importlib.util
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from dense_retrieval import (
    INDEX_DIR,
    QUERY_INSTRUCTION,
    build_or_load_index,
    embed_texts,
)
from rag_common import BASE_DIR, DATA_DIR, load_chunks

LIGHT_KEYWORDS_PATH = INDEX_DIR / "light_rag_keywords.json"
TOP_K = 4
PPR_ALPHA = 0.85


def load_lesson02():
    spec = importlib.util.spec_from_file_location(
        "graph02", BASE_DIR / "02_graph_rag.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def add_edge(adj: dict, u: str, v: str, weight: float) -> None:
    adj.setdefault(u, {})
    adj.setdefault(v, {})
    adj[u][v] = adj[u].get(v, 0.0) + weight
    adj[v][u] = adj[v].get(u, 0.0) + weight


def build_hippo_graph(
    triples: list[dict], docs: dict[str, str]
) -> tuple[dict, dict[str, set[str]]]:
    adj: dict[str, dict[str, float]] = {}
    entity_sources: dict[str, set[str]] = defaultdict(set)
    entities = sorted(
        {triple["subject"] for triple in triples}
        | {triple["object"] for triple in triples}
    )
    for triple in triples:
        subject = triple["subject"]
        obj = triple["object"]
        source = triple["source"]
        add_edge(adj, f"e:{subject}", f"e:{obj}", 1.0)
        add_edge(adj, f"e:{subject}", f"p:{source}", 1.0)
        add_edge(adj, f"e:{obj}", f"p:{source}", 1.0)
        entity_sources[subject].add(source)
        entity_sources[obj].add(source)

    # 实体在文档正文中出现，也连一条较小权重的边，缓解三元组只覆盖部分文档的问题
    lowered_docs = {source: text.lower() for source, text in docs.items()}
    for entity in entities:
        if len(entity) < 2:
            continue
        needle = entity.lower()
        for source, text in lowered_docs.items():
            if needle in text:
                add_edge(adj, f"e:{entity}", f"p:{source}", 0.5)
                entity_sources[entity].add(source)
    return adj, entity_sources


def link_entities(query: str, entities: list[str]) -> list[str]:
    lowered = query.lower()
    return sorted(
        {
            entity
            for entity in entities
            if len(entity) >= 2 and entity.lower() in lowered
        }
    )


def personalized_pagerank(
    adj: dict[str, dict[str, float]],
    seeds: dict[str, float],
    alpha: float = PPR_ALPHA,
    iterations: int = 60,
    tolerance: float = 1e-9,
) -> dict[str, float]:
    nodes = list(adj)
    index = {node: position for position, node in enumerate(nodes)}
    total = sum(seeds.values())
    if total <= 0:
        return {node: 0.0 for node in nodes}
    teleport = np.zeros(len(nodes))
    for node, weight in seeds.items():
        if node in index:
            teleport[index[node]] = weight / total
    probabilities = teleport.copy()

    # 预计算转移概率 P[u][v] = w / degree(u)
    transitions = []
    for node in nodes:
        neighbors = adj[node]
        degree = sum(neighbors.values())
        transitions.append(
            [
                (index[neighbor], weight / degree)
                for neighbor, weight in neighbors.items()
            ]
            if degree > 0
            else []
        )

    for _ in range(iterations):
        updated = (1.0 - alpha) * teleport
        for u, row in enumerate(transitions):
            mass = probabilities[u]
            if mass == 0:
                continue
            for v, probability in row:
                updated[v] += alpha * mass * probability
        if np.abs(updated - probabilities).sum() < tolerance:
            probabilities = updated
            break
        probabilities = updated
    return {node: float(probabilities[i]) for i, node in enumerate(nodes)}


def hippo_retrieve(
    query: str,
    adj: dict,
    entities: list[str],
    top_k: int = TOP_K,
) -> tuple[list[str], list[str]]:
    linked = link_entities(query, entities)
    seeds = {f"e:{entity}": 1.0 for entity in linked}
    if not seeds:
        return [], []
    if not any(node in adj for node in seeds):
        return linked, []
    ranks = personalized_pagerank(adj, seeds)
    passages = sorted(
        (
            (score, node[2:])
            for node, score in ranks.items()
            if node.startswith("p:")
        ),
        reverse=True,
    )
    return linked, [source for _, source in passages[:top_k]]


def extract_light_keywords(
    lesson02, queries: list[dict]
) -> dict[str, dict[str, list[str]]]:
    INDEX_DIR.mkdir(exist_ok=True)
    cache: dict[str, dict[str, list[str]]] = {}
    if LIGHT_KEYWORDS_PATH.exists():
        cache = json.loads(LIGHT_KEYWORDS_PATH.read_text(encoding="utf-8"))

    changed = False
    for item in queries:
        query = item["query"]
        if query in cache:
            continue
        prompt = (
            "请从下面的问题中提取两类关键词，用于图检索。\n"
            "- low_level：具体的实体、术语、方法、工具名\n"
            "- high_level：更抽象的主题、关系或背景词\n"
            "只输出 JSON："
            '{"low_level":["..."],"high_level":["..."]}\n\n'
            f"问题：{query}"
        )
        # 复用 Lesson 02 的 LLM 客户端（同课程内）
        text = lesson02.llm_text(prompt, temperature=0.0)
        match = re.search(r"\{.*\}", text, re.S)
        parsed = None
        if match:
            try:
                parsed = json.loads(match.group(0))
            except json.JSONDecodeError:
                parsed = None
        if not isinstance(parsed, dict):
            parsed = {}
        low = [
            str(value).strip()
            for value in parsed.get("low_level", [])
            if str(value).strip()
        ][:8]
        high = [
            str(value).strip()
            for value in parsed.get("high_level", [])
            if str(value).strip()
        ][:8]
        cache[query] = {"low_level": low, "high_level": high}
        changed = True
        print(f"  抽取关键词：{query[:26]} -> {cache[query]}")

    if changed:
        LIGHT_KEYWORDS_PATH.write_text(
            json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return cache


def rank_rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, source in enumerate(ranking, 1):
            scores[source] += 1.0 / (k + rank)
    return sorted(scores, key=lambda source: (-scores[source], source))


def light_retrieve(
    query: str,
    keywords: dict[str, list[str]],
    entity_sources: dict[str, set[str]],
    relation_sources: dict[str, set[str]],
    docs: dict[str, str],
    top_k: int = TOP_K,
) -> list[str]:
    low_scores: dict[str, float] = defaultdict(float)
    high_scores: dict[str, float] = defaultdict(float)
    low_keywords = keywords.get("low_level", [])
    high_keywords = keywords.get("high_level", [])

    for keyword in low_keywords:
        needle = keyword.lower()
        for entity, sources in entity_sources.items():
            entity_lower = entity.lower()
            if needle in entity_lower or entity_lower in needle:
                for source in sources:
                    low_scores[source] += 1.0

    for keyword in high_keywords:
        needle = keyword.lower()
        for relation, sources in relation_sources.items():
            relation_lower = relation.lower()
            if needle in relation_lower or relation_lower in needle:
                for source in sources:
                    high_scores[source] += 1.0
        for source, text in docs.items():
            count = text.lower().count(needle)
            if count:
                high_scores[source] += min(count, 3) * 0.5

    low_ranking = sorted(
        low_scores, key=lambda source: (-low_scores[source], source)
    )
    high_ranking = sorted(
        high_scores, key=lambda source: (-high_scores[source], source)
    )
    if not low_ranking and not high_ranking:
        return []
    return rank_rrf([low_ranking, high_ranking])[:top_k]


def source_coverage(selected: list[str], expected: list[str]) -> float:
    if not expected:
        return 0.0
    return len(set(selected) & set(expected)) / len(set(expected))


def source_mrr(selected: list[str], expected: list[str]) -> float:
    if not expected:
        return 0.0
    values = []
    for source in expected:
        if source in selected:
            values.append(1.0 / (selected.index(source) + 1))
        else:
            values.append(0.0)
    return sum(values) / len(values)


def dense_source_ranking(
    chunks: list[dict], vectors: np.ndarray, query: str
) -> list[str]:
    query_vector = embed_texts([QUERY_INSTRUCTION + query])[0]
    scores = vectors @ query_vector
    best: dict[str, float] = {}
    for index, chunk in enumerate(chunks):
        source = chunk["source"]
        best[source] = max(best.get(source, -1e9), float(scores[index]))
    return sorted(best, key=lambda source: (-best[source], source))


def main() -> None:
    lesson02 = load_lesson02()
    triples = lesson02.build_or_load_triples()
    queries = lesson02.MULTIHOP_QUERIES
    docs = {
        path.name: path.read_text(encoding="utf-8")
        for path in sorted(DATA_DIR.glob("*.md"))
    }
    chunks = load_chunks()
    chunk_vectors = build_or_load_index(chunks)
    adj, entity_sources = build_hippo_graph(triples, docs)
    entities = sorted(
        {triple["subject"] for triple in triples}
        | {triple["object"] for triple in triples}
    )
    relation_sources: dict[str, set[str]] = defaultdict(set)
    for triple in triples:
        relation_sources[triple["relation"]].add(triple["source"])

    print("=" * 92)
    print("HippoRAG-lite（PPR）vs LightRAG-lite（双级关键词）vs Dense")
    print("=" * 92)
    print(
        f"三元组：{len(triples)}；实体：{len(entities)}；"
        f"图节点：{len(adj)}；查询：{len(queries)}"
    )

    light_keywords = extract_light_keywords(lesson02, queries)

    dense_coverages = []
    hippo_coverages = []
    light_coverages = []
    dense_mrrs = []
    hippo_mrrs = []
    light_mrrs = []

    for item in queries:
        query = item["query"]
        expected = item["sources"]

        dense_ranking = dense_source_ranking(chunks, chunk_vectors, query)
        dense_top = dense_ranking[:TOP_K]
        dense_cov = source_coverage(dense_top, expected)
        dense_mrr = source_mrr(dense_top, expected)

        linked, hippo_top = hippo_retrieve(query, adj, entities)
        hippo_cov = source_coverage(hippo_top, expected)
        hippo_mrr = source_mrr(hippo_top, expected)

        light_top = light_retrieve(
            query,
            light_keywords.get(query, {}),
            entity_sources,
            relation_sources,
            docs,
        )
        light_cov = source_coverage(light_top, expected)
        light_mrr = source_mrr(light_top, expected)

        dense_coverages.append(dense_cov)
        hippo_coverages.append(hippo_cov)
        light_coverages.append(light_cov)
        dense_mrrs.append(dense_mrr)
        hippo_mrrs.append(hippo_mrr)
        light_mrrs.append(light_mrr)

        print("\n" + "-" * 92)
        print(f"问题：{query}")
        print(f"  需要来源：{expected}")
        print(
            f"  Dense   top{TOP_K}={dense_top}  覆盖={dense_cov:.0%} MRR={dense_mrr:.2f}"
        )
        print(
            f"  Hippo   链接实体={linked or '（无）'}  "
            f"top{TOP_K}={hippo_top}  覆盖={hippo_cov:.0%} MRR={hippo_mrr:.2f}"
        )
        print(
            f"  Light   关键词={light_keywords.get(query, {})}  "
            f"top{TOP_K}={light_top}  覆盖={light_cov:.0%} MRR={light_mrr:.2f}"
        )

    print("\n" + "=" * 92)
    print("汇总（5 条多跳查询）")
    print("=" * 92)
    print(f"{'方法':<16} {'平均覆盖率':>10} {'来源 MRR':>8} {'覆盖 100% 的查询数':>18}")
    print("-" * 58)
    for name, coverages, mrrs in [
        ("Dense", dense_coverages, dense_mrrs),
        ("HippoRAG-lite", hippo_coverages, hippo_mrrs),
        ("LightRAG-lite", light_coverages, light_mrrs),
    ]:
        print(
            f"{name:<16} {sum(coverages) / len(coverages):>9.0%} "
            f"{sum(mrrs) / len(mrrs):>8.3f} "
            f"{sum(value >= 1.0 for value in coverages):>18}/5"
        )

    print(
        "\n说明：\n"
        "1. HippoRAG 的核心是“实体图 + 个性化 PageRank”，用图扩散替代纯向量匹配；\n"
        "2. 本课的 PPR 以查询中命中的实体为种子，传播到 passage 节点；\n"
        "3. 实体链接只做字符串命中，真实 HippoRAG 还会用 embedding/同义边做链接；\n"
        "4. LightRAG 用 LLM 抽取 low/high 两级关键词，再分别查实体/关系/文档；\n"
        "5. 小图 + 5 条查询只用于理解机制，不能代表真实规模效果；\n"
        "6. 生产图 RAG 还需要增量更新、实体消歧、社区检测与存储（Neo4j 等）。"
    )


if __name__ == "__main__":
    main()
