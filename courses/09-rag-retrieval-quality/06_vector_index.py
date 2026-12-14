"""Lesson 06：向量索引 —— 暴力检索 vs IVF vs PQ

在 20,000 条 128 维合成向量上比较：
1. 暴力检索（exact/brute force）：100% 召回，O(N) 扫描
2. IVF（倒排文件）：先找最近的 nprobe 个聚类中心，只扫描这些簇
3. PQ（乘积量化）：把向量切成 m 段，每段用 256 个码字编码，压缩存储
4. IVF + PQ：先用 IVF 缩小候选，再用 PQ 近似打分

指标：
- recall@10：与暴力检索的 top-10 重合比例
- latency/query：单条查询平均耗时（numpy 实现，绝对值不代表 FAISS）
- memory：索引占用的浮点/编码字节数

说明：合成数据带聚类结构，便于观察 IVF 的 recall/latency 权衡；
真实数据请用 FAISS / HNSWlib / ScaNN 等优化实现。

运行：
    uv run python 06_vector_index.py
"""

import time

import numpy as np

N = 20_000
DIM = 128
N_CLUSTERS = 2_000
N_QUERIES = 200
TOP_K = 10

# 合成数据的块结构：128 维 = 16 块 × 8 维，每块有 32 种模式。
# 真实 embedding 往往也有低维/块状结构，PQ 才能用少量码字逼近。
BLOCK = 8
N_BLOCKS = DIM // BLOCK
N_PATTERNS = 32

NLIST = 64
NPROBE_VALUES = (1, 4, 8, 16)
TRAIN_SIZE = 5_000

PQ_M = 16
PQ_KSUB = 256
PQ_TRAIN_SIZE = 3_000
PQ_ITERS = 8


# ---------- 数据 ----------
def make_dataset() -> tuple[np.ndarray, np.ndarray]:
    """生成带“全局簇 + 块模式”的合成向量。

    - 每个全局簇由 16 个块模式拼成；
    - 每条向量来自一个全局簇，并叠加少量噪声；
    这样 IVF 能利用全局簇，PQ 能利用每个 8 维块的低基数模式。
    """
    rng = np.random.default_rng(42)

    patterns = rng.normal(size=(N_BLOCKS, N_PATTERNS, BLOCK)).astype(np.float32)
    patterns /= np.linalg.norm(patterns, axis=2, keepdims=True)

    center_patterns = rng.integers(
        0, N_PATTERNS, size=(N_CLUSTERS, N_BLOCKS)
    )
    centers = np.zeros((N_CLUSTERS, DIM), dtype=np.float32)
    for block in range(N_BLOCKS):
        start = block * BLOCK
        centers[:, start : start + BLOCK] = patterns[block][
            center_patterns[:, block]
        ]
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)

    labels = rng.integers(0, N_CLUSTERS, size=N)
    vectors = centers[labels] + 0.04 * rng.normal(
        size=(N, DIM)
    ).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)

    query_labels = rng.integers(0, N_CLUSTERS, size=N_QUERIES)
    queries = centers[query_labels] + 0.04 * rng.normal(
        size=(N_QUERIES, DIM)
    ).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    return vectors, queries


# ---------- k-means ----------
def kmeans(
    vectors: np.ndarray,
    k: int,
    iters: int = 10,
    seed: int = 0,
    normalize_centers: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = len(vectors)

    # k-means++ 初始化：比随机选点稳定，尤其适合 256 个 PQ 码字
    centers = np.empty((k, vectors.shape[1]), dtype=vectors.dtype)
    centers[0] = vectors[rng.integers(n)]
    closest = ((vectors - centers[0]) ** 2).sum(axis=1)
    for index in range(1, k):
        total = float(closest.sum())
        probs = closest / total if total > 0 else np.full(n, 1.0 / n)
        centers[index] = vectors[rng.choice(n, p=probs)]
        distance = ((vectors - centers[index]) ** 2).sum(axis=1)
        closest = np.minimum(closest, distance)

    labels = np.zeros(n, dtype=int)
    for _ in range(iters):
        if normalize_centers:
            sims = vectors @ centers.T
            labels = sims.argmax(axis=1)
        else:
            distances = (
                (vectors**2).sum(axis=1)[:, None]
                - 2 * vectors @ centers.T
                + (centers**2).sum(axis=1)[None, :]
            )
            labels = distances.argmin(axis=1)
            sims = -distances

        counts = np.bincount(labels, minlength=k)
        for cluster in np.where(counts == 0)[0]:
            farthest = int(np.argmin(sims[np.arange(len(vectors)), labels]))
            labels[farthest] = cluster

        new_centers = np.zeros_like(centers)
        np.add.at(new_centers, labels, vectors)
        counts = np.bincount(labels, minlength=k).astype(np.float32)
        new_centers /= np.clip(counts[:, None], 1.0, None)

        if normalize_centers:
            norms = np.linalg.norm(new_centers, axis=1, keepdims=True)
            new_centers /= np.clip(norms, 1e-12, None)

        if np.allclose(new_centers, centers, atol=1e-5):
            centers = new_centers
            break
        centers = new_centers

    return centers, labels


# ---------- 精确检索 ----------
def exact_top_k(query: np.ndarray, vectors: np.ndarray, k: int = TOP_K) -> np.ndarray:
    scores = vectors @ query
    candidates = np.argpartition(-scores, k)[:k]
    return candidates[np.argsort(-scores[candidates])]


def top_k_from_scores(
    scores: np.ndarray, candidate_ids: np.ndarray, k: int = TOP_K
) -> np.ndarray:
    order = np.argsort(-scores)[:k]
    return candidate_ids[order]


# ---------- IVF ----------
def build_ivf(
    vectors: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, list[np.ndarray], float]:
    started = time.perf_counter()
    sample = vectors[rng.choice(len(vectors), size=TRAIN_SIZE, replace=False)]
    centers, _ = kmeans(sample, NLIST, iters=10, seed=1)
    assignments = (vectors @ centers.T).argmax(axis=1)
    lists = [
        np.where(assignments == cluster)[0].astype(np.int32)
        for cluster in range(NLIST)
    ]
    build_seconds = time.perf_counter() - started
    return centers, lists, build_seconds


def ivf_search(
    query: np.ndarray,
    vectors: np.ndarray,
    centers: np.ndarray,
    lists: list[np.ndarray],
    nprobe: int,
) -> np.ndarray:
    probe = np.argsort(-(centers @ query))[:nprobe]
    candidates = np.concatenate([lists[cluster] for cluster in probe if len(lists[cluster])])
    scores = vectors[candidates] @ query
    return top_k_from_scores(scores, candidates)


# ---------- PQ ----------
def build_pq(
    vectors: np.ndarray, rng: np.random.Generator
) -> tuple[list[np.ndarray], np.ndarray, list[np.ndarray], float]:
    started = time.perf_counter()
    sample = vectors[rng.choice(len(vectors), size=PQ_TRAIN_SIZE, replace=False)]
    sub_dim = DIM // PQ_M
    codebooks: list[np.ndarray] = []
    code_norms_sq: list[np.ndarray] = []
    codes = np.zeros((len(vectors), PQ_M), dtype=np.uint8)

    for part in range(PQ_M):
        start = part * sub_dim
        end = start + sub_dim
        sub_sample = sample[:, start:end]
        centers, _ = kmeans(
            sub_sample,
            PQ_KSUB,
            iters=PQ_ITERS,
            seed=100 + part,
            normalize_centers=False,
        )
        codebooks.append(centers)
        code_norms_sq.append((centers**2).sum(axis=1).astype(np.float32))

        sub_vectors = vectors[:, start:end]
        distances = (
            (sub_vectors**2).sum(axis=1)[:, None]
            - 2 * sub_vectors @ centers.T
            + (centers**2).sum(axis=1)[None, :]
        )
        codes[:, part] = distances.argmin(axis=1).astype(np.uint8)

    build_seconds = time.perf_counter() - started
    return codebooks, codes, code_norms_sq, build_seconds


def pq_table(query: np.ndarray, codebooks: list[np.ndarray]) -> np.ndarray:
    """查询对每个子空间码字的点积表，形状 (m, ksub)。"""
    sub_dim = DIM // PQ_M
    table = np.zeros((PQ_M, PQ_KSUB), dtype=np.float32)
    for part in range(PQ_M):
        q_sub = query[part * sub_dim : (part + 1) * sub_dim]
        table[part] = codebooks[part] @ q_sub
    return table


def pq_scores(
    table: np.ndarray,
    codes: np.ndarray,
    code_norms_sq: list[np.ndarray],
    candidate_ids: np.ndarray | None = None,
) -> np.ndarray:
    if candidate_ids is not None:
        codes = codes[candidate_ids]
    dots = table[np.arange(PQ_M)[None, :], codes].sum(axis=1)
    # 近似余弦：查询已归一化，重建向量需要按码字范数归一
    norm_sq = np.zeros(len(codes), dtype=np.float32)
    for part in range(PQ_M):
        norm_sq += code_norms_sq[part][codes[:, part]]
    return dots / np.sqrt(np.clip(norm_sq, 1e-12, None))


# ---------- 评测 ----------
def recall_at_k(approx: np.ndarray, exact: np.ndarray, k: int = TOP_K) -> float:
    return len(set(approx[:k].tolist()) & set(exact[:k].tolist())) / k


def benchmark(queries: np.ndarray, vectors: np.ndarray) -> None:
    rng = np.random.default_rng(7)
    exact_results = [exact_top_k(query, vectors) for query in queries]

    print(f"数据规模：{len(vectors):,} × {DIM}，查询 {len(queries)} 条")
    print(
        f"真实簇数：{N_CLUSTERS:,}，平均每簇 {N / N_CLUSTERS:.1f} 条；"
        f"浮点向量内存：{vectors.nbytes / 1024 / 1024:.1f} MB"
    )

    # 暴力检索
    started = time.perf_counter()
    for query in queries:
        exact_top_k(query, vectors)
    exact_ms = (time.perf_counter() - started) / len(queries) * 1000

    centers, lists, ivf_build_seconds = build_ivf(vectors, rng)
    print(
        f"\nIVF 构建：nlist={NLIST}，训练样本={TRAIN_SIZE}，"
        f"耗时 {ivf_build_seconds:.2f}s"
    )
    print("簇大小：", end="")
    sizes = [len(cluster) for cluster in lists]
    print(
        f"min={min(sizes)} median={int(np.median(sizes))} max={max(sizes)}"
    )

    ivf_rows = []
    for nprobe in NPROBE_VALUES:
        started = time.perf_counter()
        recalls = []
        for query, exact in zip(queries, exact_results):
            approx = ivf_search(query, vectors, centers, lists, nprobe)
            recalls.append(recall_at_k(approx, exact))
        latency = (time.perf_counter() - started) / len(queries) * 1000
        ivf_rows.append((nprobe, float(np.mean(recalls)), latency))

    codebooks, codes, code_norms_sq, pq_build_seconds = build_pq(vectors, rng)
    pq_memory = codes.nbytes + sum(book.nbytes for book in codebooks)
    print(
        f"\nPQ 构建：m={PQ_M}，ksub={PQ_KSUB}，"
        f"耗时 {pq_build_seconds:.2f}s"
    )
    print(
        f"PQ 内存：{pq_memory / 1024 / 1024:.2f} MB，"
        f"压缩比 {vectors.nbytes / pq_memory:.1f}×"
    )

    # 诊断：重建误差与码字使用率
    sub_dim = DIM // PQ_M
    recon = np.empty_like(vectors)
    for part, book in enumerate(codebooks):
        recon[:, part * sub_dim : (part + 1) * sub_dim] = book[codes[:, part]]
    relative_error = np.linalg.norm(vectors - recon, axis=1) / np.linalg.norm(
        vectors, axis=1
    )
    used_codes = [len(np.unique(codes[:, part])) for part in range(PQ_M)]
    print(
        f"PQ 重建相对误差：mean={relative_error.mean():.3f} "
        f"p95={np.percentile(relative_error, 95):.3f}"
    )
    print(
        f"码字使用：min={min(used_codes)} max={max(used_codes)} "
        f"（每段共 {PQ_KSUB} 个）"
    )

    started = time.perf_counter()
    pq_recalls = []
    for query, exact in zip(queries, exact_results):
        table = pq_table(query, codebooks)
        scores = pq_scores(table, codes, code_norms_sq)
        candidates = np.arange(len(vectors))
        approx = top_k_from_scores(scores, candidates)
        pq_recalls.append(recall_at_k(approx, exact))
    pq_latency = (time.perf_counter() - started) / len(queries) * 1000
    pq_recall = float(np.mean(pq_recalls))

    # IVF + PQ
    combined_rows = []
    for nprobe in (4, 8):
        started = time.perf_counter()
        recalls = []
        for query, exact in zip(queries, exact_results):
            probe = np.argsort(-(centers @ query))[:nprobe]
            candidates = np.concatenate(
                [lists[cluster] for cluster in probe if len(lists[cluster])]
            )
            table = pq_table(query, codebooks)
            scores = pq_scores(table, codes, code_norms_sq, candidates)
            approx = top_k_from_scores(scores, candidates)
            recalls.append(recall_at_k(approx, exact))
        latency = (time.perf_counter() - started) / len(queries) * 1000
        combined_rows.append((nprobe, float(np.mean(recalls)), latency))

    print("\n" + "=" * 86)
    print("索引对比（recall@10 vs 暴力检索）")
    print("=" * 86)
    print(
        f"{'方案':<24} {'recall@10':>10} {'延迟/查询':>12} {'内存':>12}"
    )
    print("-" * 62)
    print(
        f"{'暴力检索':<24} {'100.0%':>10} {exact_ms:>10.2f}ms "
        f"{vectors.nbytes / 1024 / 1024:>10.1f}MB"
    )
    for nprobe, recall, latency in ivf_rows:
        print(
            f"{f'IVF nprobe={nprobe}':<24} {recall:>9.1%} "
            f"{latency:>10.2f}ms {vectors.nbytes / 1024 / 1024:>10.1f}MB"
        )
    print(
        f"{'PQ m=16 ksub=256':<24} {pq_recall:>9.1%} "
        f"{pq_latency:>10.2f}ms {pq_memory / 1024 / 1024:>10.2f}MB"
    )
    for nprobe, recall, latency in combined_rows:
        print(
            f"{f'IVF({nprobe}) + PQ':<24} {recall:>9.1%} "
            f"{latency:>10.2f}ms {pq_memory / 1024 / 1024:>10.2f}MB"
        )

    print(
        "\n说明：\n"
        "1. IVF 用 nprobe 控制“扫描多少簇”，nprobe 越大 recall 越高、延迟越大；\n"
        "2. PQ 用码字近似向量，内存大幅下降，但会损失精度；\n"
        "3. IVF+PQ 先用粗聚类缩小候选，再用 PQ 打分，是常见的组合；\n"
        "4. 本课是 numpy 实现，绝对值不代表 FAISS；真实服务应使用 "
        "FAISS/HNSWlib/ScaNN 等多线程/GPU 实现；\n"
        "5. HNSW 是图索引，通常在亿级向量上提供更好的 recall-latency 曲线，"
        "但内存开销和构建复杂度更高；\n"
        "6. 合成数据每簇约 10 条，recall@10 更接近“是否找对簇”；"
        "真实数据应结合 recall@k 与端到端任务评测。"
    )


def main() -> None:
    vectors, queries = make_dataset()
    benchmark(queries, vectors)


if __name__ == "__main__":
    main()
