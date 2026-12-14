"""Lesson 05：稀疏检索与后期交互（轻量实验）

真实 SPLADE / ColBERT 需要专门的神经网络模型；本课不下载新模型，
用本地 qwen3 和现有 embedding 做两个“机制近似”：

A. SPLADE-lite：LLM 关键词扩展 + BM25
   - 文档扩展：为每个分块生成关键词，追加到索引文本（类似 Doc2Query）
   - 查询扩展：为查询生成同义词/相关词，用较低权重加入 BM25
   说明：真正的 SPLADE 由模型学习稀疏词权重；本课演示“稀疏扩展”的收益与噪声。

B. Late interaction-lite：句级 MaxSim
   - 把分块拆成句子并分别编码
   - 查询也拆成句级单元
   - 分数 = 每个查询单元在文档单元上的最大相似度之和（ColBERT MaxSim 的粗粒度版）
   说明：真正的 ColBERT 是 token 级 late interaction；本课用句子级近似。

运行：
    uv run python 05_sparse_late.py
"""

import hashlib
import json
import os
import re

import numpy as np

from dense_retrieval import (
    EMBED_MODEL,
    QUERY_INSTRUCTION,
    build_or_load_index,
    client,
    embed_texts,
)
from rag_common import (
    BASE_DIR,
    BM25,
    load_chunks,
    load_eval,
    match_rank,
    split_sentences,
    tokenize,
)

INDEX_DIR = BASE_DIR / "index"
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
PROMPT_VERSION = "sparse-late-v1"
EXPANSION_WEIGHT = 0.35


# ---------- LLM 与关键词解析 ----------
def llm_text(system: str, user: str, max_tokens: int = 180) -> str:
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system + " /no_think"},
            {"role": "user", "content": user},
        ],
        temperature=0.2,
        max_tokens=max_tokens,
    )
    return (response.choices[0].message.content or "").strip()


def parse_keywords(content: str, max_terms: int = 8) -> list[str]:
    content = content.replace("\n", "、")
    parts = re.split(r"[、,，;；\s]+", content)
    keywords: list[str] = []
    for part in parts:
        term = part.strip("《》\"'“”‘’。.：:()（）[]【】-")
        if not term or len(term) > 16:
            continue
        if term not in keywords:
            keywords.append(term)
    return keywords[:max_terms]


def cache_fingerprint(texts: list[str]) -> str:
    return hashlib.sha256(
        (LLM_MODEL + PROMPT_VERSION + "".join(texts)).encode("utf-8")
    ).hexdigest()[:12]


# ---------- 文档扩展 ----------
def load_or_build_doc_expansion(chunks: list[dict]) -> dict[int, list[str]]:
    INDEX_DIR.mkdir(exist_ok=True)
    fingerprint = cache_fingerprint([chunk["text"] for chunk in chunks])
    path = INDEX_DIR / f"sparse_docs_{fingerprint}.json"

    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        print(f"加载文档扩展缓存：{path.name}")
        return {int(key): value for key, value in raw.items()}

    print(f"为 {len(chunks)} 个分块生成关键词扩展（模型 {LLM_MODEL}）...")
    expansions: dict[int, list[str]] = {}
    for index, chunk in enumerate(chunks, 1):
        prompt = (
            "请为下面的文档片段生成 5-8 个检索关键词或同义词，"
            "覆盖其中的关键术语、方法名和结论。"
            "只输出关键词，用顿号分隔，不要编号，不要解释。\n\n"
            + chunk["text"][:600]
        )
        content = llm_text(
            "你是检索关键词生成器，只输出关键词列表。", prompt, max_tokens=160
        )
        expansions[index - 1] = parse_keywords(content)
        if index % 10 == 0 or index == len(chunks):
            print(f"  已处理 {index}/{len(chunks)}")

    path.write_text(
        json.dumps(expansions, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"文档扩展缓存已保存：{path.name}")
    return expansions


# ---------- 查询扩展 ----------
def load_or_build_query_expansion(queries: list[str]) -> dict[str, list[str]]:
    INDEX_DIR.mkdir(exist_ok=True)
    fingerprint = cache_fingerprint(queries)
    path = INDEX_DIR / f"sparse_queries_{fingerprint}.json"

    if path.exists():
        print(f"加载查询扩展缓存：{path.name}")
        return json.loads(path.read_text(encoding="utf-8"))

    print(f"为 {len(queries)} 条查询生成同义词扩展...")
    expansions: dict[str, list[str]] = {}
    for index, query in enumerate(queries, 1):
        prompt = (
            "请为下面的检索查询生成 4-6 个相关词、同义词或缩写，"
            "用于扩展关键词检索。只输出词语，用顿号分隔，不要解释。\n\n"
            f"查询：{query}"
        )
        content = llm_text(
            "你是查询扩展器，只输出相关词列表。", prompt, max_tokens=120
        )
        keywords = parse_keywords(content, max_terms=6)
        if not keywords:
            # 偶尔模型会返回空内容，补一次更明确的指令
            retry_prompt = prompt + "\n请至少输出 3 个词语，不要留空。"
            content = llm_text(
                "你是查询扩展器，只输出相关词列表。", retry_prompt, max_tokens=120
            )
            keywords = parse_keywords(content, max_terms=6)
        expansions[query] = keywords
        if index % 5 == 0 or index == len(queries):
            print(f"  已处理 {index}/{len(queries)}")

    path.write_text(
        json.dumps(expansions, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"查询扩展缓存已保存：{path.name}")
    return expansions


# ---------- BM25 索引与带权查询 ----------
def build_bm25(
    chunks: list[dict], expansions: dict[int, list[str]] | None = None
) -> BM25:
    docs_tokens = []
    for index, chunk in enumerate(chunks):
        text = chunk["text"]
        if expansions:
            keywords = expansions.get(index, [])
            # 重复一次，提升扩展词的证据权重
            text += "\n" + " ".join(keywords * 2)
        docs_tokens.append(tokenize(text) + tokenize(chunk["heading"]))
    return BM25(docs_tokens)


def weighted_query_ranking(
    bm25: BM25,
    query: str,
    query_expansions: list[str],
    weight: float = EXPANSION_WEIGHT,
) -> list[tuple[float, int]]:
    weights: dict[str, float] = {}
    for term in tokenize(query):
        weights[term] = 1.0
    for term in tokenize(" ".join(query_expansions)):
        if term not in weights:
            weights[term] = weight

    scores = np.zeros(bm25.n_docs, dtype=np.float32)
    for term, term_weight in weights.items():
        for doc_index in range(bm25.n_docs):
            scores[doc_index] += term_weight * bm25.score([term], doc_index)

    order = np.argsort(-scores)
    return [(float(scores[index]), int(index)) for index in order]


def evaluate(
    ranking_fn,
    chunks: list[dict],
    eval_set: list[dict],
) -> tuple[float, float, float]:
    hit1 = hit4 = 0
    mrr = 0.0
    for item in eval_set:
        ranked = ranking_fn(item["query"])
        rank = match_rank(ranked, chunks, item)
        if rank:
            hit1 += rank == 1
            hit4 += rank <= 4
            mrr += 1.0 / rank
    n = len(eval_set)
    return hit1 / n, hit4 / n, mrr / n


# ---------- 句级 late interaction ----------
def build_units(chunks: list[dict]) -> tuple[list[str], np.ndarray, np.ndarray]:
    units: list[str] = []
    unit_to_chunk: list[int] = []
    for chunk_index, chunk in enumerate(chunks):
        for sentence in split_sentences(chunk["text"]):
            if len(sentence) < 8:
                continue
            units.append(sentence)
            unit_to_chunk.append(chunk_index)

    fingerprint = hashlib.sha256(
        (EMBED_MODEL + "".join(units)).encode("utf-8")
    ).hexdigest()[:12]
    path = INDEX_DIR / f"late_units_{fingerprint}.npz"

    if path.exists():
        vectors = np.load(path)["vectors"]
        print(f"加载句级向量缓存：{path.name}  shape={vectors.shape}")
    else:
        print(f"编码 {len(units)} 个句级单元（模型 {EMBED_MODEL}）...")
        vectors = embed_texts(units)
        np.savez(path, vectors=vectors)
        print(f"句级向量已保存：{path.name}")

    return units, np.asarray(unit_to_chunk, dtype=int), vectors


def late_interaction_scores(
    query: str,
    units: list[str],
    unit_to_chunk: np.ndarray,
    unit_vectors: np.ndarray,
    chunk_count: int,
) -> np.ndarray:
    query_units = [part for part in split_sentences(query) if part.strip()]
    if not query_units:
        query_units = [query]

    query_vectors = embed_texts(
        [QUERY_INSTRUCTION + part for part in query_units]
    )
    similarities = query_vectors @ unit_vectors.T  # (查询单元, 文档单元)

    chunk_scores = np.zeros(chunk_count, dtype=np.float32)
    for query_index in range(len(query_units)):
        chunk_max = np.full(chunk_count, -1.0, dtype=np.float32)
        for unit_index, chunk_index in enumerate(unit_to_chunk):
            value = float(similarities[query_index, unit_index])
            if value > chunk_max[chunk_index]:
                chunk_max[chunk_index] = value
        chunk_scores += np.clip(chunk_max, 0.0, None)

    return chunk_scores


def ranking_from_scores(scores: np.ndarray) -> list[tuple[float, int]]:
    order = np.argsort(-scores)
    return [(float(scores[index]), int(index)) for index in order]


# ---------- 主流程 ----------
def main() -> None:
    chunks = load_chunks()
    eval_set = load_eval()
    queries = [item["query"] for item in eval_set]

    doc_expansions = load_or_build_doc_expansion(chunks)
    query_expansions = load_or_build_query_expansion(queries)

    print("\n扩展示例：")
    for index in (0, 6, 14):
        print(
            f"  分块 {index} {chunks[index]['source']}："
            f"{doc_expansions[index][:6]}"
        )
    for query in queries[:2]:
        print(f"  查询「{query}」-> {query_expansions[query]}")

    bm25_base = build_bm25(chunks)
    bm25_doc = build_bm25(chunks, doc_expansions)

    configs = [
        (
            "BM25",
            lambda query: bm25_base.top_k(query, len(chunks)),
        ),
        (
            "BM25 + 文档扩展",
            lambda query: bm25_doc.top_k(query, len(chunks)),
        ),
        (
            "BM25 + 查询扩展",
            lambda query: weighted_query_ranking(
                bm25_base, query, query_expansions[query]
            ),
        ),
        (
            "BM25 + 两者",
            lambda query: weighted_query_ranking(
                bm25_doc, query, query_expansions[query]
            ),
        ),
    ]

    results = []
    for name, ranking_fn in configs:
        results.append((name, evaluate(ranking_fn, chunks, eval_set)))

    print("\n" + "=" * 76)
    print("A. 稀疏检索：BM25 + LLM 扩展（SPLADE-lite）")
    print("=" * 76)
    print(f"{'方案':<22} {'hit@1':>8} {'hit@4':>8} {'MRR':>8}")
    print("-" * 50)
    for name, (hit1, hit4, mrr) in results:
        print(f"{name:<22} {hit1:>7.1%} {hit4:>7.1%} {mrr:>8.3f}")

    # 句级 late interaction
    units, unit_to_chunk, unit_vectors = build_units(chunks)
    whole_vectors = build_or_load_index(chunks)

    print("\n编码 16 条查询向量（整块 dense 对照）...")
    query_vectors = {
        query: embed_texts([QUERY_INSTRUCTION + query])[0] for query in queries
    }
    dense_scores = {
        query: whole_vectors @ query_vectors[query] for query in queries
    }

    print("计算 16 条查询的句级 MaxSim 分数...")
    late_scores = {
        query: late_interaction_scores(
            query, units, unit_to_chunk, unit_vectors, len(chunks)
        )
        for query in queries
    }

    def hybrid_ranking(query: str, alpha: float) -> list[tuple[float, int]]:
        # 两者都是余弦分数，直接线性加权；alpha 控制句级信号的占比
        combined = (1 - alpha) * dense_scores[query] + alpha * late_scores[query]
        return ranking_from_scores(combined)

    def late_rerank_dense(query: str, pool: int = 20) -> list[tuple[float, int]]:
        dense_order = np.argsort(-dense_scores[query])
        pool_ids = [int(index) for index in dense_order[:pool]]
        rest_ids = [int(index) for index in dense_order[pool:]]
        reranked = sorted(pool_ids, key=lambda index: -late_scores[query][index])
        ranked = [
            (float(late_scores[query][index]), index) for index in reranked
        ] + [
            (float(dense_scores[query][index]), index) for index in rest_ids
        ]
        return ranked

    late_configs = [
        (
            "Dense 整块",
            lambda query: ranking_from_scores(dense_scores[query]),
        ),
        (
            "句级 MaxSim 独立",
            lambda query: ranking_from_scores(late_scores[query]),
        ),
        (
            "Dense + MaxSim α=0.05",
            lambda query: hybrid_ranking(query, 0.05),
        ),
        (
            "Dense + MaxSim α=0.1",
            lambda query: hybrid_ranking(query, 0.1),
        ),
        (
            "Dense + MaxSim α=0.2",
            lambda query: hybrid_ranking(query, 0.2),
        ),
        (
            "MaxSim rerank top-20",
            lambda query: late_rerank_dense(query),
        ),
    ]

    late_results = [
        (name, evaluate(ranking_fn, chunks, eval_set))
        for name, ranking_fn in late_configs
    ]

    print("\n" + "=" * 76)
    print("B. 后期交互：句级 MaxSim vs 整块 bi-encoder")
    print("=" * 76)
    print(
        f"句级单元数：{len(units)}，"
        f"平均每块 {len(units) / len(chunks):.1f} 个"
    )
    print(f"{'方案':<26} {'hit@1':>8} {'hit@4':>8} {'MRR':>8}")
    print("-" * 54)
    for name, (hit1, hit4, mrr) in late_results:
        print(f"{name:<26} {hit1:>7.1%} {hit4:>7.1%} {mrr:>8.3f}")

    print(
        "\n说明：\n"
        "1. SPLADE-lite 用 LLM 关键词扩展近似稀疏扩展，"
        "不是真正的 SPLADE 模型；\n"
        "2. 文档扩展补充同义词和术语，查询扩展用低权重降低噪声；\n"
        "3. 句级 MaxSim 是 ColBERT token 级 late interaction 的粗粒度近似，"
        "本课语料上单独使用明显不如整块 dense；\n"
        "4. 把句级 MaxSim 混入 dense 也没有提升（α=0.05 持平，α≥0.1 变差），"
        "说明“切开句子再取 max”并不能复现 ColBERT；\n"
        "5. 真正的 ColBERT 依赖 token 级表示和端到端训练，"
        "不能只用现成 bi-encoder 近似；\n"
        "6. SPLADE-lite 与句级 MaxSim 都增加索引/查询成本，需用评测集验证净收益。"
    )


if __name__ == "__main__":
    main()
