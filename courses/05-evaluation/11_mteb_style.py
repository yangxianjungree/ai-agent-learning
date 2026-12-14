"""Lesson 11：MTEB 式多任务 embedding 评测

MTEB 不只测检索，而是把 embedding 放到多类任务上比较：
- Retrieval：查询检索文档（nDCG@4 / MRR / hit@4）
- Reranking：在给定候选文档子集里重排（MAP@4）
- STS：句子对语义相似度与人工分数的相关性（Spearman / Pearson）
- Classification：文档向量做 leave-one-out kNN 分类（accuracy / macro-F1）
- Clustering：k-means 聚类与类别标签的一致性（ARI / NMI）
- PairClassification：相似句对二分类（Average Precision）

本课用 Course 05 的 16 篇文档、16 条查询和 30 条人工相似度句对，
在本地 qwen3-embedding:0.6b 上跑一个 **MTEB-style 小型评测套件**。
不是官方 MTEB leaderboard：数据和任务规模都小得多，只用于理解评测维度。

运行：
    uv run python 11_mteb_style.py
"""

import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np

from dense_retrieval import (
    EMBED_MODEL,
    INDEX_DIR,
    QUERY_INSTRUCTION,
    embed_texts,
)
from rag_common import BASE_DIR, load_chunks

CATEGORY_BY_DOC = {
    "01-what-is-ai-agent.md": "agent",
    "02-tool-calling.md": "agent",
    "03-context-management.md": "agent",
    "13-multi-agent.md": "agent",
    "04-rag-intro.md": "retrieval",
    "05-chunking.md": "retrieval",
    "06-embeddings.md": "retrieval",
    "07-bm25.md": "retrieval",
    "08-vector-index.md": "retrieval",
    "09-hybrid-search.md": "retrieval",
    "10-rag-evaluation.md": "reliability",
    "11-hallucination.md": "reliability",
    "14-safety.md": "reliability",
    "12-mcp.md": "deployment",
    "15-local-models.md": "deployment",
    "16-fine-tuning-vs-rag.md": "deployment",
}

STS_PAIRS = [
    ("RAG 适合知识频繁变化、需要引用来源的场景", "知识经常更新且要求给出引用时，应该使用 RAG", 5),
    ("RAG 适合知识频繁变化、需要引用来源的场景", "微调适合固定风格和格式，不适合注入大量事实知识", 2),
    ("BM25 通过词频和逆文档频率给文档打分", "BM25 是一种基于词项匹配的稀疏检索方法", 4),
    ("BM25 通过词频和逆文档频率给文档打分", "RRF 按多个检索器的排名倒数求和", 1),
    ("混合检索用 RRF 融合 BM25 和向量检索的结果", "Hybrid 检索通常用倒数排名融合合并稀疏和稠密召回", 5),
    ("混合检索用 RRF 融合 BM25 和向量检索的结果", "Dense 检索把文本编码成向量并用余弦相似度比较", 2),
    ("HNSW 是一种近似最近邻索引，用图结构加速检索", "HNSW 通过图索引在召回率和延迟之间做权衡", 4),
    ("HNSW 是一种近似最近邻索引，用图结构加速检索", "IVF 先用聚类粗筛再在少量桶内精搜", 2),
    ("给 Agent 文件权限时应遵循最小权限原则", "Agent 只应获得完成任务所必需的最小文件权限", 5),
    ("给 Agent 文件权限时应遵循最小权限原则", "高风险操作应该要求人类审批", 3),
    ("间接提示注入是指恶意指令藏在检索到的文档里", "攻击者把指令写进网页或文档，诱导模型执行", 4),
    ("间接提示注入是指恶意指令藏在检索到的文档里", "多租户 ACL 必须在检索前过滤文档", 2),
    ("上下文过长时可以直接截断、做摘要或使用 RAG", "长对话超出上下文窗口时，可以截断历史、压缩摘要或只检索相关片段", 5),
    ("上下文过长时可以直接截断、做摘要或使用 RAG", "分块大小常取几百 token，重叠约 10% 到 20%", 2),
    ("模型产生幻觉的常见原因是训练数据不足或问题超出知识范围", "当问题超出模型知识边界时，模型可能编造答案", 4),
    ("模型产生幻觉的常见原因是训练数据不足或问题超出知识范围", "RAG 可以给模型提供可引用的外部资料", 2),
    ("MCP 用 JSON-RPC 标准化工具、资源和提示词的调用", "MCP 的核心概念包括 Tools、Resources 和 Prompts", 5),
    ("MCP 用 JSON-RPC 标准化工具、资源和提示词的调用", "Tool calling 时模型返回工具名和参数，真正的函数由应用执行", 3),
    ("Ollama 可以在 Apple Silicon 上利用 GPU 加速推理", "在 Mac 上 Ollama 能用 Metal 加速模型运行", 4),
    ("Ollama 可以在 Apple Silicon 上利用 GPU 加速推理", "Q4_K_M 量化把模型权重量化到 4 bit 左右", 2),
    ("向量检索适合语义相似但词面不同的查询", "Dense retrieval 能召回意思相近但用词不同的文本", 5),
    ("向量检索适合语义相似但词面不同的查询", "BM25 擅长精确术语匹配", 2),
    ("今天天气很好，适合出去散步", "RAG 是一种检索增强生成方法", 0),
    ("请给我讲一个程序员笑话", "编译器、程序员和 bug 的幽默故事", 3),
    ("多 Agent 系统常见的模式有规划-执行和主管-评审", "多 Agent 协作会带来额外的通信成本和错误传播", 2),
    ("多 Agent 系统常见的模式有规划-执行和主管-评审", "Supervisor 负责分配任务，Reviewer 负责检查输出", 4),
    ("评估检索质量常用 hit@k、MRR 和 nDCG", "检索评测会看正确来源是否出现在前 k 个结果中", 4),
    ("评估检索质量常用 hit@k、MRR 和 nDCG", "评估答案质量可以看事实正确性和引用支持", 2),
    ("分块时重叠窗口通常取块大小的 10% 到 20%", "chunk overlap 一般设置为 chunk size 的 10%-20%", 5),
    ("分块时重叠窗口通常取块大小的 10% 到 20%", "上下文管理需要在信息保留和 token 成本之间权衡", 2),
]


def load_docs() -> tuple[list[str], list[str]]:
    chunks = load_chunks()
    by_source: dict[str, list[str]] = {}
    for chunk in chunks:
        by_source.setdefault(chunk["source"], []).append(chunk["text"])
    sources = sorted(by_source)
    docs = ["\n".join(by_source[source]) for source in sources]
    return sources, docs


def load_queries() -> list[dict]:
    return json.loads((BASE_DIR / "eval_queries.json").read_text(encoding="utf-8"))


def embed_cached(key: str, texts: list[str]) -> np.ndarray:
    INDEX_DIR.mkdir(exist_ok=True)
    fingerprint = hashlib.sha256(
        (EMBED_MODEL + "|" + key + "|" + "\n".join(texts)).encode("utf-8")
    ).hexdigest()[:12]
    path = INDEX_DIR / f"mteb_{key}_{fingerprint}.npz"
    if path.exists():
        return np.load(path)["vectors"]
    vectors = embed_texts(texts)
    np.savez(path, vectors=vectors)
    return vectors


def embed_unique(texts: list[str]) -> dict[str, np.ndarray]:
    unique = list(dict.fromkeys(texts))
    vectors = embed_cached("sts", unique)
    return {text: vector for text, vector in zip(unique, vectors)}


def ndcg_at_k(rank: int, k: int) -> float:
    if rank is None or rank > k:
        return 0.0
    return 1.0 / math.log2(rank + 1)


def macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    labels = sorted(set(y_true))
    f1s = []
    for label in labels:
        tp = sum(t == label and p == label for t, p in zip(y_true, y_pred))
        fp = sum(t != label and p == label for t, p in zip(y_true, y_pred))
        fn = sum(t == label and p != label for t, p in zip(y_true, y_pred))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        f1s.append(f1)
    return sum(f1s) / len(f1s)


def average_rank(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    index = 0
    while index < len(order):
        end = index
        while end + 1 < len(order) and values[order[end + 1]] == values[order[index]]:
            end += 1
        rank = (index + end) / 2 + 1
        for position in range(index, end + 1):
            ranks[order[position]] = rank
        index = end + 1
    return ranks


def pearson(x: list[float], y: list[float]) -> float:
    mean_x = sum(x) / len(x)
    mean_y = sum(y) / len(y)
    numerator = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y))
    denominator = math.sqrt(
        sum((a - mean_x) ** 2 for a in x) * sum((b - mean_y) ** 2 for b in y)
    )
    return numerator / denominator if denominator else 0.0


def spearman(x: list[float], y: list[float]) -> float:
    return pearson(average_rank(x), average_rank(y))


def kmeans(vectors: np.ndarray, k: int, seed: int = 0, restarts: int = 10):
    rng = random.Random(seed)
    best_inertia = float("inf")
    best_labels = None
    for _ in range(restarts):
        indices = rng.sample(range(len(vectors)), k)
        centers = vectors[indices].copy()
        labels = np.zeros(len(vectors), dtype=int)
        for _ in range(50):
            distances = ((vectors[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            new_labels = distances.argmin(axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for cluster in range(k):
                members = vectors[labels == cluster]
                if len(members):
                    centers[cluster] = members.mean(axis=0)
        inertia = sum(
            ((vectors[i] - centers[labels[i]]) ** 2).sum()
            for i in range(len(vectors))
        )
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
    return best_labels, best_inertia


def adjusted_rand_index(y_true: list[str], y_pred: list[int]) -> float:
    labels_true = sorted(set(y_true))
    labels_pred = sorted(set(y_pred))
    table = {
        (a, b): 0
        for a in labels_true
        for b in labels_pred
    }
    for true, pred in zip(y_true, y_pred):
        table[(true, int(pred))] += 1
    row_sums = [sum(table[(a, b)] for b in labels_pred) for a in labels_true]
    col_sums = [sum(table[(a, b)] for a in labels_true) for b in labels_pred]
    comb2 = lambda n: n * (n - 1) / 2
    sum_comb = sum(comb2(count) for count in table.values())
    sum_rows = sum(comb2(count) for count in row_sums)
    sum_cols = sum(comb2(count) for count in col_sums)
    total = comb2(len(y_true))
    expected = sum_rows * sum_cols / total if total else 0.0
    max_index = 0.5 * (sum_rows + sum_cols)
    denominator = max_index - expected
    return (sum_comb - expected) / denominator if denominator else 0.0


def normalized_mutual_information(y_true: list[str], y_pred: list[int]) -> float:
    n = len(y_true)
    labels_true = sorted(set(y_true))
    labels_pred = sorted(set(y_pred))
    table = {(a, b): 0 for a in labels_true for b in labels_pred}
    for true, pred in zip(y_true, y_pred):
        table[(true, int(pred))] += 1
    row_sums = {a: sum(table[(a, b)] for b in labels_pred) for a in labels_true}
    col_sums = {b: sum(table[(a, b)] for a in labels_true) for b in labels_pred}
    mutual = 0.0
    for (a, b), count in table.items():
        if count == 0:
            continue
        mutual += (count / n) * math.log(
            (count * n) / (row_sums[a] * col_sums[b])
        )
    entropy_true = -sum(
        (count / n) * math.log(count / n) for count in row_sums.values() if count
    )
    entropy_pred = -sum(
        (count / n) * math.log(count / n) for count in col_sums.values() if count
    )
    denominator = (entropy_true + entropy_pred) / 2
    return mutual / denominator if denominator else 0.0


def average_precision(scores: list[float], labels: list[int]) -> float:
    order = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
    positives = sum(labels)
    hits = 0
    precision_sum = 0.0
    for rank, index in enumerate(order, 1):
        if labels[index]:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / positives if positives else 0.0


def main() -> None:
    sources, docs = load_docs()
    chunks = load_chunks()
    queries = load_queries()
    doc_vectors = embed_cached("docs", docs)
    chunk_vectors = embed_cached("chunks", [chunk["text"] for chunk in chunks])
    query_texts = [item["query"] for item in queries]
    query_vectors = embed_cached("queries_instruct", [QUERY_INSTRUCTION + q for q in query_texts])
    raw_query_vectors = embed_cached("queries_raw", query_texts)

    relevant_by_query = [
        {
            index
            for index, chunk in enumerate(chunks)
            if chunk["source"] == item["source"]
            and item.get("gold", "") in chunk["text"]
        }
        for item in queries
    ]
    if any(not relevant for relevant in relevant_by_query):
        raise RuntimeError("存在没有匹配到 gold 分块的查询")

    print("=" * 88)
    print(f"MTEB-style 评测：{EMBED_MODEL}")
    print("=" * 88)
    print(
        f"检索语料：{len(chunks)} 个分块（{len(docs)} 篇文档）；"
        f"查询：{len(queries)} 条；STS 句对：{len(STS_PAIRS)} 对"
    )

    # ---------- 1. Retrieval（分块级，gold 来自 eval_queries.json） ----------
    def dcg(gains: list[float]) -> float:
        return sum(
            (2**gain - 1) / math.log2(rank + 1)
            for rank, gain in enumerate(gains, 1)
        )

    def retrieval_metrics(q_vecs: np.ndarray) -> dict[str, float]:
        ndcg_values = []
        mrr_values = []
        hit_values = []
        for row, relevant in enumerate(relevant_by_query):
            scores = chunk_vectors @ q_vecs[row]
            order = [int(index) for index in np.argsort(-scores)]
            gains = [1.0 if index in relevant else 0.0 for index in order[:4]]
            ideal = [1.0] * min(len(relevant), 4)
            ndcg_values.append(dcg(gains) / dcg(ideal))
            first_rank = next(
                (
                    rank
                    for rank, index in enumerate(order, 1)
                    if index in relevant
                ),
                None,
            )
            mrr_values.append(
                1.0 / first_rank
                if first_rank is not None and first_rank <= 10
                else 0.0
            )
            hit_values.append(
                1.0 if any(index in relevant for index in order[:4]) else 0.0
            )
        return {
            "nDCG@4": sum(ndcg_values) / len(ndcg_values),
            "MRR@10": sum(mrr_values) / len(mrr_values),
            "hit@4": sum(hit_values) / len(hit_values),
        }

    retrieval = retrieval_metrics(query_vectors)
    retrieval_raw = retrieval_metrics(raw_query_vectors)

    # ---------- 2. Reranking（1 个 gold 分块 + 3 个干扰分块） ----------
    rng = random.Random(42)
    rerank_ndcg = []
    rerank_ap = []
    for row, relevant in enumerate(relevant_by_query):
        gold_index = min(relevant)
        distractors = rng.sample(
            [index for index in range(len(chunks)) if index not in relevant], 3
        )
        candidates = [gold_index] + distractors
        scores = [float(chunk_vectors[index] @ query_vectors[row]) for index in candidates]
        order = [candidates[index] for index in np.argsort(-np.array(scores))]
        gains = [1.0 if index in relevant else 0.0 for index in order]
        rerank_ndcg.append(dcg(gains) / dcg([1.0]))
        hits = 0
        precision_sum = 0.0
        for rank, gain in enumerate(gains, 1):
            if gain:
                hits += 1
                precision_sum += hits / rank
        rerank_ap.append(precision_sum / len(relevant))
    reranking = {
        "nDCG@4": sum(rerank_ndcg) / len(rerank_ndcg),
        "MAP@4": sum(rerank_ap) / len(rerank_ap),
    }

    # ---------- 3. STS ----------
    all_sts_texts = [text for pair in STS_PAIRS for text in pair[:2]]
    text_vectors = embed_unique(all_sts_texts)
    cosines = []
    human_scores = []
    for left, right, score in STS_PAIRS:
        cosines.append(float(text_vectors[left] @ text_vectors[right]))
        human_scores.append(float(score))
    sts = {
        "Spearman": spearman(cosines, human_scores),
        "Pearson": pearson(cosines, human_scores),
    }

    # ---------- 4. Classification（leave-one-out kNN，k=3） ----------
    labels = [CATEGORY_BY_DOC[source] for source in sources]
    predictions = []
    for index in range(len(sources)):
        similarities = doc_vectors @ doc_vectors[index]
        similarities[index] = -1.0
        nearest = np.argsort(-similarities)[:3]
        neighbor_labels = [labels[j] for j in nearest]
        counts = {
            label: neighbor_labels.count(label) for label in set(neighbor_labels)
        }
        prediction = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]
        predictions.append(prediction)
    classification = {
        "accuracy": sum(a == b for a, b in zip(labels, predictions)) / len(labels),
        "macro_f1": macro_f1(labels, predictions),
    }

    # ---------- 5. Clustering（k-means，k=4） ----------
    clusters, inertia = kmeans(doc_vectors, 4)
    clustering = {
        "ARI": adjusted_rand_index(labels, list(clusters)),
        "NMI": normalized_mutual_information(labels, list(clusters)),
        "inertia": inertia,
    }

    # ---------- 6. PairClassification ----------
    pair_labels = [1 if score >= 4 else 0 for _, _, score in STS_PAIRS]
    pair_ap = average_precision(cosines, pair_labels)
    best_f1 = 0.0
    best_threshold = 0.0
    for threshold in [value / 100 for value in range(0, 101)]:
        preds = [1 if cosine >= threshold else 0 for cosine in cosines]
        tp = sum(p and q for p, q in zip(pair_labels, preds))
        fp = sum((not p) and q for p, q in zip(pair_labels, preds))
        fn = sum(p and (not q) for p, q in zip(pair_labels, preds))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    pair_classification = {
        "AP": pair_ap,
        "best_F1": best_f1,
        "best_threshold": best_threshold,
    }

    print("\n" + "=" * 88)
    print("各任务结果")
    print("=" * 88)
    print(f"Retrieval        nDCG@4={retrieval['nDCG@4']:.3f} "
          f"MRR@10={retrieval['MRR@10']:.3f} hit@4={retrieval['hit@4']:.1%}")
    print(f"  └ 无查询指令   nDCG@4={retrieval_raw['nDCG@4']:.3f} "
          f"MRR@10={retrieval_raw['MRR@10']:.3f} hit@4={retrieval_raw['hit@4']:.1%}")
    print(f"Reranking        nDCG@4={reranking['nDCG@4']:.3f} "
          f"MAP@4={reranking['MAP@4']:.3f}")
    print(f"STS              Spearman={sts['Spearman']:.3f} "
          f"Pearson={sts['Pearson']:.3f}")
    print(f"Classification   accuracy={classification['accuracy']:.1%} "
          f"macro-F1={classification['macro_f1']:.3f}")
    print(f"Clustering       ARI={clustering['ARI']:.3f} "
          f"NMI={clustering['NMI']:.3f}")
    print(f"PairClassification AP={pair_classification['AP']:.3f} "
          f"best-F1={pair_classification['best_F1']:.3f} "
          f"@cos={pair_classification['best_threshold']:.2f}")

    print("\n分类混淆（leave-one-out kNN）：")
    for source, true, pred in zip(sources, labels, predictions):
        mark = "✓" if true == pred else "✗"
        print(f"  {mark} {source:<30} true={true:<11} pred={pred}")

    print("\nSTS 明细（cosine vs human）：")
    for (left, right, score), cosine in zip(STS_PAIRS, cosines):
        print(f"  human={score} cos={cosine:.3f}  {left[:24]} | {right[:24]}")

    print("\n" + "=" * 88)
    print("汇总表（MTEB-style，不是官方 leaderboard）")
    print("=" * 88)
    print(f"{'Task':<20} {'Metric':<16} {'Score':>8}")
    print("-" * 48)
    table = [
        ("Retrieval", "nDCG@4", retrieval["nDCG@4"]),
        ("Retrieval", "MRR@10", retrieval["MRR@10"]),
        ("Retrieval", "hit@4", retrieval["hit@4"]),
        ("Reranking", "nDCG@4", reranking["nDCG@4"]),
        ("Reranking", "MAP@4", reranking["MAP@4"]),
        ("STS", "Spearman", sts["Spearman"]),
        ("STS", "Pearson", sts["Pearson"]),
        ("Classification", "accuracy", classification["accuracy"]),
        ("Classification", "macro-F1", classification["macro_f1"]),
        ("Clustering", "ARI", clustering["ARI"]),
        ("Clustering", "NMI", clustering["NMI"]),
        ("PairClassification", "AP", pair_classification["AP"]),
    ]
    for task, metric, value in table:
        print(f"{task:<20} {metric:<16} {value:>8.3f}")

    print(
        "\n说明：\n"
        "1. MTEB 用多类任务避免“只看检索分数”误导选型；不同任务的强项可能不同；\n"
        "2. 本课数据量很小（16 文档 / 30 句对），置信区间很宽，不能直接对比官方榜单；\n"
        "3. Retrieval 中查询指令对 qwen3-embedding 的影响可以单独消融；\n"
        "4. STS 与 PairClassification 共用句对，但前者看相关性、后者看阈值分类；\n"
        "5. 真正选型应使用官方 MTEB 任务、领域内标注数据和下游 RAG 评测共同判断；\n"
        "6. 分类/聚类结果只是 embedding 结构的粗略信号，慎用少量样本下结论。"
    )


if __name__ == "__main__":
    main()
