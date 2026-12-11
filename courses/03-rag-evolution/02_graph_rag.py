"""Lesson 02：GraphRAG 迷你实现

流程：
1. 用 qwen3 从每篇文档中抽取「实体-关系-实体」三元组
2. 用 networkx 建小知识图，检测社区，并为每个社区生成摘要
3. 查询时先做实体链接，再取实体的邻域分块；社区摘要提供全局上下文
4. 在多跳问题上对比向量检索与图检索

图检索擅长把「跨文档、靠关系连接」的信息拉到一起；
向量检索擅长单点语义匹配。两者不是替代关系。

所有中间产物缓存在 index/ 下，重复运行不会重复调用模型。

运行：
    uv run python 02_graph_rag.py
"""

import hashlib
import json
import os
import re

import networkx as nx
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

from dense_retrieval import (
    INDEX_DIR,
    QUERY_INSTRUCTION,
    build_or_load_index,
    dense_search,
    embed_texts,
)
from rag_common import DATA_DIR, load_chunks

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("LLM_API_KEY", "ollama"),
)
MODEL = os.getenv("LLM_MODEL", "qwen3:8b")

TOP_K = 6
TRIPLES_PATH = INDEX_DIR / "graph_triples.json"
SUMMARIES_PATH = INDEX_DIR / "graph_summaries.json"

SYSTEM = "你是一个严谨的中文信息抽取助手，只输出要求的内容。 /no_think"

# 多跳/关系型问题：需要同时覆盖多个来源文档
MULTIHOP_QUERIES = [
    {
        "query": "BM25 和向量检索各自擅长什么？混合检索如何结合它们？",
        "sources": ["06-embeddings.md", "07-bm25.md", "09-hybrid-search.md"],
    },
    {
        "query": "给 Agent 文件权限的安全措施，和 MCP 的权限控制有什么相通之处？",
        "sources": ["12-mcp.md", "14-safety.md"],
    },
    {
        "query": "模型调用工具的过程是怎样的？MCP 与这个过程是什么关系？",
        "sources": ["02-tool-calling.md", "12-mcp.md"],
    },
    {
        "query": "上下文太长会有什么问题？上下文管理和 RAG 分别怎么应对？",
        "sources": ["03-context-management.md", "04-rag-intro.md"],
    },
    {
        "query": "混合检索里的 RRF 怎么计算？它和 BM25、向量检索是什么关系？",
        "sources": ["06-embeddings.md", "07-bm25.md", "09-hybrid-search.md"],
    },
]

ANSWER_SYSTEM = (
    "你是一个严谨的文档问答助手。"
    "只根据提供的资料和知识子图摘要回答问题；资料不足时说明缺少什么。"
    "回答末尾用编号列出引用。 /no_think"
)


# ---------- 通用 ----------
def llm_text(prompt: str, temperature: float = 0.2) -> str:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
    )
    return (response.choices[0].message.content or "").strip()


def parse_json_array(text: str) -> list:
    match = re.search(r"\[.*\]", text, re.S)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    return data if isinstance(data, list) else []


def clean_entity(value) -> str:
    text = re.sub(r"\s+", " ", str(value)).strip().strip("\"'")
    return text[:60]


# ---------- 1. 实体关系抽取 ----------
def extract_triples(source: str, text: str) -> list[dict]:
    prompt = (
        "从下面的文档中抽取实体和它们之间的关系。\n"
        '输出 JSON 数组，每个元素是 {"subject":"实体","relation":"关系","object":"实体"}。\n'
        "实体用原文中的名词短语（概念、方法、工具、文件等）；"
        "关系用简短动词或短语；最多 10 条。\n"
        "只输出 JSON，不要解释。\n\n"
        f"文档（{source}）：\n{text[:1200]}"
    )

    for attempt in range(2):
        if attempt == 1:
            prompt += "\n\n提醒：上次输出不是合法 JSON。本次只输出一个 JSON 数组。"
        data = parse_json_array(llm_text(prompt))
        triples = []
        for item in data:
            if not isinstance(item, dict):
                continue
            subject = clean_entity(item.get("subject", ""))
            relation = clean_entity(item.get("relation", ""))
            obj = clean_entity(item.get("object", ""))
            if subject and relation and obj and subject != obj:
                triples.append(
                    {
                        "subject": subject,
                        "relation": relation,
                        "object": obj,
                        "source": source,
                    }
                )
        if triples:
            return triples

    print(f"    ⚠️ 解析失败，跳过：{source}")
    return []


def build_or_load_triples() -> list[dict]:
    INDEX_DIR.mkdir(exist_ok=True)
    if TRIPLES_PATH.exists():
        triples = json.loads(TRIPLES_PATH.read_text(encoding="utf-8"))
        print(f"加载已有三元组：{len(triples)} 条")
        return triples

    documents = {
        path.name: path.read_text(encoding="utf-8")
        for path in sorted(DATA_DIR.glob("*.md"))
    }
    print(f"抽取实体关系：{len(documents)} 篇文档（每篇 1 次模型调用）...")
    triples = []
    for i, (source, text) in enumerate(documents.items(), 1):
        print(f"  {i}/{len(documents)}  {source}")
        triples.extend(extract_triples(source, text))

    TRIPLES_PATH.write_text(
        json.dumps(triples, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"已保存 {len(triples)} 条三元组 → {TRIPLES_PATH.name}")
    return triples


# ---------- 2. 建图与社区摘要 ----------
def build_graph(triples: list[dict]) -> nx.Graph:
    graph = nx.Graph()
    for triple in triples:
        subject, obj = triple["subject"], triple["object"]
        if graph.has_edge(subject, obj):
            data = graph[subject][obj]
            data["weight"] += 1
            data["relations"].add(triple["relation"])
            data["sources"].add(triple["source"])
        else:
            graph.add_edge(
                subject,
                obj,
                weight=1,
                relations={triple["relation"]},
                sources={triple["source"]},
            )
    return graph


def community_key(nodes) -> str:
    return hashlib.sha256("|".join(sorted(nodes)).encode("utf-8")).hexdigest()[:12]


def build_or_load_summaries(
    graph: nx.Graph, communities: list[set]
) -> dict[str, str]:
    INDEX_DIR.mkdir(exist_ok=True)
    cache: dict[str, str] = {}
    if SUMMARIES_PATH.exists():
        cache = json.loads(SUMMARIES_PATH.read_text(encoding="utf-8"))

    for community in communities:
        nodes = sorted(community)
        if len(nodes) < 2:
            continue
        key = community_key(nodes)
        if key in cache:
            continue

        lines = []
        subgraph = graph.subgraph(nodes)
        for u, v, data in list(subgraph.edges(data=True))[:20]:
            relation = "；".join(sorted(data["relations"]))
            lines.append(f"{u} --{relation}--> {v}")
        prompt = (
            "下面是知识图谱中的一个社区（一组紧密相关的实体和关系）。"
            "请用 2 到 3 句中文总结它的主题和关键结论，不要编造。\n\n"
            + "\n".join(lines)
        )
        cache[key] = llm_text(prompt, temperature=0.3)

    SUMMARIES_PATH.write_text(
        json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return cache


# ---------- 3. 实体链接与图检索 ----------
def build_entity_chunk_map(graph: nx.Graph, chunks: list[dict]) -> dict[str, list[int]]:
    mapping: dict[str, list[int]] = {}
    lowered = [chunk["text"].lower() for chunk in chunks]
    for node in graph.nodes():
        key = node.lower()
        indices = [i for i, text in enumerate(lowered) if key in text]
        if indices:
            mapping[node] = indices
    return mapping


def load_entity_vectors(names: list[str]) -> np.ndarray:
    fingerprint = hashlib.sha256("|".join(sorted(names)).encode("utf-8")).hexdigest()[:12]
    path = INDEX_DIR / f"entity_emb_{fingerprint}.npz"
    if path.exists():
        return np.load(path)["vectors"]
    print(f"编码 {len(names)} 个实体名...")
    vectors = embed_texts(names)
    np.savez(path, vectors=vectors)
    return vectors


def entity_link(
    query: str, names: list[str], vectors: np.ndarray, top_n: int = 5
) -> list[tuple[str, float]]:
    query_vector = embed_texts([QUERY_INSTRUCTION + query])[0]
    scores = vectors @ query_vector
    order = np.argsort(-scores)[:top_n]
    return [(names[i], float(scores[i])) for i in order]


def graph_search(
    query: str,
    graph: nx.Graph,
    entity_chunks: dict[str, list[int]],
    names: list[str],
    entity_vectors: np.ndarray,
    chunks: list[dict],
    dense_vectors: np.ndarray,
    k: int = TOP_K,
    fill_with_dense: bool = True,
) -> tuple[list[tuple[float, int]], list[tuple[str, float]]]:
    seeds = entity_link(query, names, entity_vectors)

    scores: dict[int, float] = {}
    for entity, similarity in seeds:
        related = [(entity, similarity)]
        if entity in graph:
            related += [
                (neighbor, similarity * 0.5)
                for neighbor in graph.neighbors(entity)
            ]
        for node, weight in related:
            for idx in entity_chunks.get(node, []):
                scores[idx] = max(scores.get(idx, 0.0), weight)

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    results: list[tuple[float, int]] = [
        (score, idx) for idx, score in ranked[:k]
    ]

    if fill_with_dense and len(results) < k:
        seen = {idx for _, idx in results}
        for score, idx in dense_search(query, dense_vectors, k * 2):
            if idx not in seen:
                results.append((score, idx))
                seen.add(idx)
            if len(results) >= k:
                break

    return results[:k], seeds


# ---------- 4. 评测与回答 ----------
def coverage(results: list[tuple[float, int]], chunks: list[dict], sources: list[str]) -> float:
    got = {chunks[idx]["source"] for _, idx in results}
    return len(got & set(sources)) / len(set(sources))


def answer_with_graph(
    question: str,
    results: list[tuple[float, int]],
    chunks: list[dict],
    summaries: list[str],
) -> str:
    blocks = []
    for rank, (_, idx) in enumerate(results, 1):
        chunk = chunks[idx]
        blocks.append(
            f"[{rank}] 来源：{chunk['source']}（{chunk['heading']}）\n{chunk['text']}"
        )
    summary_block = "\n".join(
        f"[G{i}] {summary}" for i, summary in enumerate(summaries, 1)
    )
    prompt = (
        "检索片段：\n\n"
        + "\n\n".join(blocks)
        + "\n\n知识子图摘要：\n"
        + (summary_block or "（无）")
        + f"\n\n问题：{question}\n\n"
        "请只根据以上资料和摘要回答，并在末尾列出引用编号。"
    )
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": ANSWER_SYSTEM},
            {"role": "user", "content": prompt},
        ],
    )
    return response.choices[0].message.content or ""


def main() -> None:
    chunks = load_chunks()
    dense_vectors = build_or_load_index(chunks)

    triples = build_or_load_triples()
    graph = build_graph(triples)
    print(f"知识图：{graph.number_of_nodes()} 个实体，{graph.number_of_edges()} 条边")

    communities = list(
        nx.algorithms.community.greedy_modularity_communities(graph)
    )
    print(f"检测到 {len(communities)} 个社区")
    summaries = build_or_load_summaries(graph, communities)

    entity_chunks = build_entity_chunk_map(graph, chunks)
    names = list(graph.nodes())
    entity_vectors = load_entity_vectors(names)

    node_community = {
        node: i for i, community in enumerate(communities) for node in community
    }

    def dense_fn(query: str, k: int) -> list[tuple[float, int]]:
        return dense_search(query, dense_vectors, k)

    def graph_only(query: str, k: int):
        return graph_search(
            query,
            graph,
            entity_chunks,
            names,
            entity_vectors,
            chunks,
            dense_vectors,
            k,
            fill_with_dense=False,
        )[0]

    def graph_fill(query: str, k: int):
        return graph_search(
            query,
            graph,
            entity_chunks,
            names,
            entity_vectors,
            chunks,
            dense_vectors,
            k,
            fill_with_dense=True,
        )[0]

    print("\n" + "=" * 72)
    print("多跳问题评测（Top-6 对所需来源的覆盖率）")
    print("=" * 72)
    per_method: dict[str, list[float]] = {}
    for name, search_fn in [
        ("Dense", dense_fn),
        ("Graph-only", graph_only),
        ("Graph+Dense", graph_fill),
    ]:
        coverages = [
            coverage(search_fn(item["query"], TOP_K), chunks, item["sources"])
            for item in MULTIHOP_QUERIES
        ]
        per_method[name] = coverages
        all_rate = sum(c == 1.0 for c in coverages) / len(coverages)
        print(
            f"  {name:<12} 平均覆盖率={sum(coverages)/len(coverages):.1%}  "
            f"全覆盖率={all_rate:.1%}"
        )

    print("\n逐条明细：")
    for i, item in enumerate(MULTIHOP_QUERIES, 1):
        print(
            f"  {i}. {item['query'][:26]:<28} "
            f"Dense={per_method['Dense'][i-1]:.0%}  "
            f"Graph+Dense={per_method['Graph+Dense'][i-1]:.0%}"
        )

    question = MULTIHOP_QUERIES[0]["query"]
    graph_results, seeds = graph_search(
        question,
        graph,
        entity_chunks,
        names,
        entity_vectors,
        chunks,
        dense_vectors,
        TOP_K,
        fill_with_dense=True,
    )

    print("\n" + "=" * 72)
    print("案例：", question)
    print("=" * 72)
    print("链接到的实体：")
    for entity, similarity in seeds:
        print(f"  - {entity}  (相似度 {similarity:.3f})")

    for title, results in [
        ("Dense Top-6", dense_fn(question, TOP_K)),
        ("Graph+Dense Top-6", graph_results),
    ]:
        print(f"\n[{title}]")
        for rank, (score, idx) in enumerate(results, 1):
            chunk = chunks[idx]
            print(
                f"  {rank}. {score:7.3f}  {chunk['source']}  «{chunk['heading']}»"
            )

    seed_communities = []
    for entity, _ in seeds:
        cid = node_community.get(entity)
        if cid is not None and cid not in seed_communities:
            seed_communities.append(cid)
    seed_summaries = []
    for cid in seed_communities[:2]:
        community = communities[cid]
        key = community_key(community)
        if key in summaries:
            seed_summaries.append(summaries[key])

    print("\n" + "=" * 72)
    print("用图检索 + 社区摘要生成回答")
    print("=" * 72)
    print(answer_with_graph(question, graph_results, chunks, seed_summaries))

    dense_avg = sum(per_method["Dense"]) / len(per_method["Dense"])
    graph_avg = sum(per_method["Graph+Dense"]) / len(per_method["Graph+Dense"])
    print("\n结论")
    print("-" * 72)
    if graph_avg < dense_avg:
        print(
            "本次图检索没有超过 Dense。原因通常是：实体抽取有噪声、"
            "实体链接不准、语料小且关系稀疏。\n"
            "GraphRAG 的价值更多体现在大规模、关系密集、需要全局或"
            "多跳总结的语料上；不要无条件用它替换向量检索。"
        )
    elif graph_avg > dense_avg:
        print("本次图检索带来了覆盖率提升，但仍需检查构图与摘要的额外成本。")
    else:
        print("本次两者打平；图检索的收益取决于语料的关系密度与抽取质量。")
    print(
        "另外：图检索把跨文档关系拉进上下文，社区摘要提供全局视角；"
        "抽取质量决定图的质量，实体链接错误会直接带偏检索。"
    )


if __name__ == "__main__":
    main()
