"""Lesson 03：RAPTOR —— 层级聚类 + 递归摘要 + 跨层检索

RAPTOR 的核心机制：
1. 叶子节点：原始分块及其向量
2. 递归聚类 + LLM 摘要：把相似的子节点聚成一类，生成更抽象的摘要节点
3. 检索时搜索整棵树（collapsed tree）：摘要节点负责主题型/多跳问题
4. 摘要命中后展开到叶子节点，保留证据与引用

本课对比：
- leaf-only：只在叶子分块上做向量检索
- raptor：在整棵树的节点上检索，摘要节点展开为叶子参与评测

评测：
A. 16 条单跳 gold 查询：hit@1 / hit@4 / MRR
B. 4 条主题型查询：6 个叶子预算内的来源覆盖率

说明：RAPTOR 原论文用 GMM 软聚类 + UMAP；本课用 k-means 硬聚类，
保留“递归摘要 + 跨层检索”的核心机制，便于本地复现。

运行：
    uv run python 03_raptor.py
"""

import hashlib
import json
import os

import numpy as np

from dense_retrieval import (
    EMBED_MODEL,
    QUERY_INSTRUCTION,
    build_or_load_index,
    client,
    embed_texts,
)
from rag_common import BASE_DIR, load_chunks, load_eval

INDEX_DIR = BASE_DIR / "index"
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")

PROMPT_VERSION = "raptor-v1"
# 57 个叶子 -> 8 个一级摘要 -> 3 个二级摘要 -> 1 个根摘要
LEVEL_PLAN = {1: 8, 2: 3, 3: 1}
KMEANS_SEED = 13
THEMATIC_BUDGET = 6

# 主题型查询：没有“唯一 gold 文本”，用期望覆盖的来源集合评测
THEMATIC_QUERIES = [
    {
        "query": (
            "这套资料从 Agent 基础、工具调用、上下文管理到 RAG、"
            "MCP、多 Agent 和本地部署，整体知识结构是什么？"
        ),
        "sources": [
            "01-what-is-ai-agent.md",
            "02-tool-calling.md",
            "04-rag-intro.md",
            "12-mcp.md",
            "13-multi-agent.md",
            "15-local-models.md",
        ],
    },
    {
        "query": (
            "RAG 的检索质量可以从哪些环节优化？"
            "请综合分块、embedding、BM25、混合检索与评测来说明。"
        ),
        "sources": [
            "05-chunking.md",
            "06-embeddings.md",
            "07-bm25.md",
            "09-hybrid-search.md",
            "10-rag-evaluation.md",
        ],
    },
    {
        "query": "部署本地 Agent 时，模型量化、向量索引和安全各要注意什么？",
        "sources": [
            "15-local-models.md",
            "08-vector-index.md",
            "14-safety.md",
        ],
    },
    {
        "query": (
            "一个完整的 Agent 系统在工具调用、上下文、知识检索"
            "和多 Agent 协作上分别有哪些核心问题？"
        ),
        "sources": [
            "02-tool-calling.md",
            "03-context-management.md",
            "04-rag-intro.md",
            "12-mcp.md",
            "13-multi-agent.md",
        ],
    },
]


# ---------- 树结构工具 ----------
def descendant_leaves(node_id: int, nodes: list[dict], memo: dict) -> list[int]:
    """返回节点覆盖的所有叶子 id；叶子返回自身。"""
    if node_id in memo:
        return memo[node_id]
    children = nodes[node_id]["children"]
    if not children:
        memo[node_id] = [node_id]
        return memo[node_id]
    result: list[int] = []
    for child in children:
        result.extend(descendant_leaves(child, nodes, memo))
    memo[node_id] = result
    return result


def descendant_sources(node_id: int, nodes: list[dict], memo: dict) -> list[str]:
    sources = {
        nodes[leaf]["source"]
        for leaf in descendant_leaves(node_id, nodes, memo)
        if nodes[leaf]["source"]
    }
    return sorted(sources)


# ---------- k-means（余弦空间，向量已归一化） ----------
def kmeans(vectors: np.ndarray, k: int, seed: int = 0, iters: int = 30) -> np.ndarray:
    n = len(vectors)
    if k >= n:
        return np.arange(n)
    if k == 1:
        return np.zeros(n, dtype=int)

    rng = np.random.default_rng(seed)
    centers = [vectors[rng.integers(n)]]

    # k-means++ 初始化
    for _ in range(1, k):
        distances = np.min(
            ((vectors[:, None, :] - np.asarray(centers)[None, :, :]) ** 2).sum(axis=-1),
            axis=1,
        )
        total = float(distances.sum())
        probs = distances / total if total > 0 else np.full(n, 1.0 / n)
        centers.append(vectors[rng.choice(n, p=probs)])

    centers = np.asarray(centers, dtype=np.float32)
    labels = np.zeros(n, dtype=int)

    for _ in range(iters):
        sims = vectors @ centers.T
        labels = sims.argmax(axis=1)

        # 空簇处理：把离自己中心最远的点挪到空簇
        for cluster in range(k):
            if np.any(labels == cluster):
                continue
            assigned = sims[np.arange(n), labels]
            labels[int(np.argmin(assigned))] = cluster

        new_centers = []
        for cluster in range(k):
            members = vectors[labels == cluster]
            center = members.mean(axis=0)
            norm = float(np.linalg.norm(center))
            new_centers.append(center / max(norm, 1e-12))
        new_centers = np.asarray(new_centers, dtype=np.float32)

        if np.allclose(new_centers, centers, atol=1e-5):
            centers = new_centers
            break
        centers = new_centers

    return labels


# ---------- LLM 摘要 ----------
def summarize_cluster(member_ids: list[int], nodes: list[dict]) -> str:
    memo: dict = {}
    entries = []
    for i, node_id in enumerate(member_ids, 1):
        sources = descendant_sources(node_id, nodes, memo)
        source_label = "、".join(sources) if sources else "上层摘要"
        text = nodes[node_id]["text"]
        entries.append(f"[片段 {i} | 来源：{source_label}]\n{text}")

    prompt = (
        "请为下面同一主题的片段写一段中文摘要，要求：\n"
        "1. 只依据给定片段，不引入外部事实；\n"
        "2. 保留关键术语、方法名、数字和结论；\n"
        "3. 120-180 字，不要 Markdown 标题，不要分点；\n"
        "4. 如果片段主题不完全一致，用一句话概括共同主题。\n\n"
        + "\n\n".join(entries)
    )

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "你是严谨的中文知识库摘要器。"
                    "只根据给定片段写作，不编造。 /no_think"
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=450,
    )
    content = (response.choices[0].message.content or "").strip()
    if not content:
        # 极端情况下回退到拼接，保证树能建完
        content = "；".join(nodes[i]["text"][:80] for i in member_ids)
    return content


# ---------- 构建 / 加载 RAPTOR 树 ----------
def cache_paths(chunks: list[dict]) -> tuple:
    fingerprint = hashlib.sha256(
        (
            LLM_MODEL
            + PROMPT_VERSION
            + "".join(chunk["text"] for chunk in chunks)
        ).encode("utf-8")
    ).hexdigest()[:12]
    return (
        INDEX_DIR / f"raptor_{fingerprint}.json",
        INDEX_DIR / f"raptor_{fingerprint}.npz",
    )


def build_or_load_tree(
    chunks: list[dict], leaf_vectors: np.ndarray
) -> tuple[list[dict], np.ndarray]:
    INDEX_DIR.mkdir(exist_ok=True)
    json_path, npz_path = cache_paths(chunks)

    if json_path.exists() and npz_path.exists():
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        nodes = payload["nodes"]
        vectors = np.load(npz_path)["vectors"]
        if len(nodes) == len(vectors):
            print(f"加载已有 RAPTOR 树：{json_path.name}  节点数={len(nodes)}")
            return nodes, vectors
        print("缓存不一致，重新构建 RAPTOR 树。")

    print(f"构建 RAPTOR 树：{len(chunks)} 个叶子，摘要模型 {LLM_MODEL}")
    nodes: list[dict] = []
    vectors: list[np.ndarray] = []

    for idx, chunk in enumerate(chunks):
        nodes.append(
            {
                "id": idx,
                "level": 0,
                "text": chunk["text"],
                "children": [],
                "source": chunk["source"],
                "heading": chunk["heading"],
            }
        )
        vectors.append(leaf_vectors[idx].astype(np.float32))

    level_ids = list(range(len(chunks)))

    for level, planned_k in LEVEL_PLAN.items():
        if len(level_ids) <= 1:
            break
        k = min(planned_k, len(level_ids))
        matrix = np.vstack([vectors[node_id] for node_id in level_ids])
        labels = kmeans(matrix, k, seed=KMEANS_SEED)

        next_ids: list[int] = []
        for cluster in range(k):
            member_positions = [i for i, label in enumerate(labels) if label == cluster]
            if not member_positions:
                continue
            member_ids = [level_ids[i] for i in member_positions]
            print(
                f"  L{level} 聚类 {cluster + 1}/{k}："
                f"{len(member_ids)} 个子节点 -> 生成摘要..."
            )
            summary = summarize_cluster(member_ids, nodes)
            summary_vector = embed_texts([summary])[0]

            new_id = len(nodes)
            nodes.append(
                {
                    "id": new_id,
                    "level": level,
                    "text": summary,
                    "children": member_ids,
                    "source": None,
                    "heading": f"L{level} 摘要 {cluster + 1}",
                }
            )
            vectors.append(summary_vector.astype(np.float32))
            next_ids.append(new_id)

        level_ids = next_ids

    vector_matrix = np.vstack(vectors).astype(np.float32)
    payload = {
        "model": LLM_MODEL,
        "embedding_model": EMBED_MODEL,
        "prompt_version": PROMPT_VERSION,
        "nodes": nodes,
    }
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    np.savez(npz_path, vectors=vector_matrix)
    print(
        f"RAPTOR 树已保存：{json_path.name}  "
        f"节点={len(nodes)}  shape={vector_matrix.shape}"
    )
    return nodes, vector_matrix


# ---------- 检索与评测 ----------
def rank_leaf_sequence(
    scores: np.ndarray,
    nodes: list[dict],
    mode: str,
    budget: int | None = None,
) -> list[int]:
    """把节点排名转换成叶子序列。

    - leaf：只保留 level 0 节点
    - raptor：按节点排名展开摘要节点，叶子去重后依次加入
    """
    if mode == "leaf":
        order = [
            int(node_id)
            for node_id in np.argsort(-scores)
            if nodes[int(node_id)]["level"] == 0
        ]
    else:
        order = [int(node_id) for node_id in np.argsort(-scores)]
        sequence: list[int] = []
        seen: set[int] = set()
        memo: dict = {}
        for node_id in order:
            for leaf in descendant_leaves(node_id, nodes, memo):
                if leaf in seen:
                    continue
                seen.add(leaf)
                sequence.append(leaf)
        order = sequence

    return order[:budget] if budget is not None else order


def encode_queries(queries: list[str]) -> list[np.ndarray]:
    return [embed_texts([QUERY_INSTRUCTION + query])[0] for query in queries]


def eval_single_hop(
    nodes: list[dict], vectors: np.ndarray, mode: str
) -> tuple[float, float, float, list[int | None]]:
    eval_set = load_eval()
    query_vectors = encode_queries([item["query"] for item in eval_set])

    hit1 = hit4 = 0
    mrr = 0.0
    ranks: list[int | None] = []

    for item, query_vector in zip(eval_set, query_vectors):
        scores = vectors @ query_vector
        sequence = rank_leaf_sequence(scores, nodes, mode)

        rank = None
        for position, leaf_id in enumerate(sequence, 1):
            node = nodes[leaf_id]
            if node["source"] != item["source"]:
                continue
            if item["gold"] and item["gold"] not in node["text"]:
                continue
            rank = position
            break

        ranks.append(rank)
        if rank:
            hit1 += rank == 1
            hit4 += rank <= 4
            mrr += 1.0 / rank

    n = len(eval_set)
    return hit1 / n, hit4 / n, mrr / n, ranks


def sources_for_nodes(node_ids: list[int], nodes: list[dict]) -> set[str]:
    """把节点集合映射为来源集合；摘要节点覆盖其所有后代叶子。"""
    memo: dict = {}
    sources: set[str] = set()
    for node_id in node_ids:
        node = nodes[node_id]
        if node["level"] == 0:
            if node["source"]:
                sources.add(node["source"])
        else:
            sources.update(descendant_sources(node_id, nodes, memo))
    return sources


def eval_thematic(
    nodes: list[dict], vectors: np.ndarray, mode: str, budget: int = THEMATIC_BUDGET
) -> tuple[dict, list[dict]]:
    """两种口径：

    - node：top-4 上下文单元（叶子或摘要）映射到的来源覆盖率
    - leaf：固定 6 个叶子预算内的来源覆盖率
    """
    query_vectors = encode_queries([item["query"] for item in THEMATIC_QUERIES])
    rows = []

    for item, query_vector in zip(THEMATIC_QUERIES, query_vectors):
        scores = vectors @ query_vector
        expected = set(item["sources"])

        if mode == "leaf":
            node_ids = [
                int(node_id)
                for node_id in np.argsort(-scores)
                if nodes[int(node_id)]["level"] == 0
            ][:4]
        else:
            node_ids = [int(node_id) for node_id in np.argsort(-scores)[:4]]
        node_sources = sources_for_nodes(node_ids, nodes)
        node_covered = node_sources & expected

        sequence = rank_leaf_sequence(scores, nodes, mode, budget=budget)
        leaf_sources = {
            nodes[leaf_id]["source"] for leaf_id in sequence if nodes[leaf_id]["source"]
        }
        leaf_covered = leaf_sources & expected

        rows.append(
            {
                "query": item["query"],
                "expected": expected,
                "node_sources": node_sources,
                "node_covered": node_covered,
                "node_coverage": len(node_covered) / len(expected),
                "leaf_sources": leaf_sources,
                "leaf_covered": leaf_covered,
                "leaf_coverage": len(leaf_covered) / len(expected),
            }
        )

    averages = {
        "node": sum(row["node_coverage"] for row in rows) / len(rows),
        "leaf": sum(row["leaf_coverage"] for row in rows) / len(rows),
    }
    return averages, rows


def show_tree(nodes: list[dict]) -> None:
    counts: dict[int, int] = {}
    for node in nodes:
        counts[node["level"]] = counts.get(node["level"], 0) + 1
    stats = " + ".join(f"L{level}:{count}" for level, count in sorted(counts.items()))
    print(f"树结构：{stats} = {len(nodes)} 个节点")
    for node in nodes:
        if node["level"] == 1:
            preview = node["text"].replace("\n", " ")[:100]
            print(f"  L1 摘要示例：{preview}...")


def show_top_nodes(
    nodes: list[dict], vectors: np.ndarray, query: str, k: int = 5
) -> None:
    query_vector = embed_texts([QUERY_INSTRUCTION + query])[0]
    scores = vectors @ query_vector
    order = np.argsort(-scores)[:k]
    print(f"\n查询：{query}")
    for rank, node_id in enumerate(order, 1):
        node = nodes[int(node_id)]
        if node["level"] == 0:
            label = f"叶子 {node['source']} / {node['heading']}"
        else:
            label = f"L{node['level']} 摘要 / {node['heading']}"
        preview = node["text"].replace("\n", " ")[:90]
        print(f"  {rank}. [{label}] score={scores[int(node_id)]:.3f}")
        print(f"     {preview}...")


def main() -> None:
    chunks = load_chunks()
    leaf_vectors = build_or_load_index(chunks)
    nodes, vectors = build_or_load_tree(chunks, leaf_vectors)

    print("\n" + "=" * 88)
    print("RAPTOR 树")
    print("=" * 88)
    show_tree(nodes)

    print("\n编码 16 条单跳查询 + 4 条主题查询...")
    single_hop = {}
    thematic = {}
    for mode in ("leaf", "raptor"):
        single_hop[mode] = eval_single_hop(nodes, vectors, mode)
        thematic[mode] = eval_thematic(nodes, vectors, mode)

    print("\n" + "=" * 88)
    print("A. 16 条单跳 gold 查询")
    print("=" * 88)
    print(f"{'模式':<12} {'hit@1':>8} {'hit@4':>8} {'MRR':>8}")
    print("-" * 40)
    for mode in ("leaf", "raptor"):
        hit1, hit4, mrr, _ = single_hop[mode]
        print(f"{mode:<12} {hit1:>7.1%} {hit4:>7.1%} {mrr:>8.3f}")

    print("\n" + "=" * 88)
    print("B. 4 条主题查询：来源覆盖率")
    print("   node = top-4 上下文单元（摘要覆盖其后代来源）")
    print(f"   leaf = 固定 {THEMATIC_BUDGET} 个叶子预算")
    print("=" * 88)
    print(f"{'模式':<12} {'node 覆盖率':>14} {'leaf 覆盖率':>14}")
    print("-" * 44)
    for mode in ("leaf", "raptor"):
        averages, _ = thematic[mode]
        print(
            f"{mode:<12} {averages['node']:>13.1%} {averages['leaf']:>13.1%}"
        )

    print("\n各查询明细：")
    for index, item in enumerate(THEMATIC_QUERIES, 1):
        print(f"\n主题 {index}：{item['query']}")
        for mode in ("leaf", "raptor"):
            row = thematic[mode][1][index - 1]
            node_missing = row["expected"] - row["node_covered"]
            leaf_missing = row["expected"] - row["leaf_covered"]
            print(
                f"  {mode:<8} node={row['node_coverage']:>5.1%}  "
                f"命中={sorted(row['node_covered'])}"
            )
            if node_missing:
                print(f"           node 未覆盖={sorted(node_missing)}")
            print(
                f"  {'':<8} leaf={row['leaf_coverage']:>5.1%}  "
                f"命中={sorted(row['leaf_covered'])}"
            )
            if leaf_missing:
                print(f"           leaf 未覆盖={sorted(leaf_missing)}")

    show_top_nodes(nodes, vectors, THEMATIC_QUERIES[1]["query"])

    print(
        "\n说明：\n"
        "1. RAPTOR 用递归摘要把“分散在多个分块里的主题”压缩到上层节点；\n"
        "2. 单跳精确查询主要依赖叶子，摘要节点可能挤占排名，未必提升；\n"
        "3. 主题型/多跳查询更可能受益于上层摘要，但聚类质量与摘要质量决定上限；\n"
        "4. 摘要构建成本 = 聚类数 × LLM 调用，叶子多时要做增量更新；\n"
        f"5. 本课缓存位于 {INDEX_DIR.name}/，删除后会自动重建。"
    )


if __name__ == "__main__":
    main()
