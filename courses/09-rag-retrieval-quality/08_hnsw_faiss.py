"""Lesson 08：FAISS 索引实战 —— Flat / IVF / PQ / HNSW

Lesson 06 用 numpy 手写了 IVF/PQ；本课换成 FAISS 生产级实现，
在同一份 20,000 × 128 合成向量上比较：

- Flat：暴力精确检索
- IVF：nprobe 1/4/8/16
- PQ：m=16、nbits=8
- HNSW：efSearch 16/64/128

指标：recall@10、延迟/查询、构建时间、索引大小。

运行：
    uv run python 08_hnsw_faiss.py
"""

import time

import faiss
import numpy as np

N = 20_000
DIM = 128
N_CLUSTERS = 2_000
N_QUERIES = 200
TOP_K = 10

BLOCK = 8
N_BLOCKS = DIM // BLOCK
N_PATTERNS = 32

NLIST = 64
PQ_M = 16
PQ_NBITS = 8
HNSW_M = 32
HNSW_EF_CONSTRUCTION = 200


def normalize(array: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    return (array / np.clip(norms, 1e-12, None)).astype(np.float32)


def make_dataset() -> tuple[np.ndarray, np.ndarray]:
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
    centers = normalize(centers)

    labels = rng.integers(0, N_CLUSTERS, size=N)
    vectors = centers[labels] + 0.04 * rng.normal(size=(N, DIM)).astype(
        np.float32
    )
    vectors = normalize(vectors)

    query_labels = rng.integers(0, N_CLUSTERS, size=N_QUERIES)
    queries = centers[query_labels] + 0.04 * rng.normal(
        size=(N_QUERIES, DIM)
    ).astype(np.float32)
    queries = normalize(queries)
    return vectors, queries


def index_size(index: faiss.Index) -> int:
    return len(faiss.serialize_index(index).tobytes())


def evaluate(
    index: faiss.Index,
    queries: np.ndarray,
    exact_ids: np.ndarray,
    k: int = TOP_K,
) -> tuple[float, float]:
    started = time.perf_counter()
    _, approx_ids = index.search(queries, k)
    latency_ms = (time.perf_counter() - started) / len(queries) * 1000.0
    recalls = [
        len(set(exact_ids[row].tolist()) & set(approx_ids[row].tolist())) / k
        for row in range(len(queries))
    ]
    return float(np.mean(recalls)), latency_ms


def main() -> None:
    faiss.omp_set_num_threads(1)
    vectors, queries = make_dataset()

    print("=" * 92)
    print("FAISS 索引对比")
    print("=" * 92)
    print(f"FAISS {faiss.__version__}")
    print(
        f"数据：{N:,} × {DIM}，查询 {N_QUERIES}，"
        f"浮点向量 {vectors.nbytes / 1024 / 1024:.1f} MB"
    )

    # 暴力检索
    started = time.perf_counter()
    flat = faiss.IndexFlatL2(DIM)
    flat.add(vectors)
    flat_build = time.perf_counter() - started
    _, exact_ids = flat.search(queries, TOP_K)
    flat_recall, flat_latency = evaluate(flat, queries, exact_ids)

    results = [
        (
            "Flat（暴力）",
            flat_recall,
            flat_latency,
            flat_build,
            index_size(flat),
        )
    ]

    # IVF
    started = time.perf_counter()
    quantizer = faiss.IndexFlatL2(DIM)
    ivf = faiss.IndexIVFFlat(quantizer, DIM, NLIST)
    ivf.train(vectors)
    ivf.add(vectors)
    ivf_build = time.perf_counter() - started
    for nprobe in (1, 4, 8, 16):
        ivf.nprobe = nprobe
        recall, latency = evaluate(ivf, queries, exact_ids)
        results.append(
            (
                f"IVF nprobe={nprobe}",
                recall,
                latency,
                ivf_build,
                index_size(ivf),
            )
        )

    # PQ
    started = time.perf_counter()
    pq = faiss.IndexPQ(DIM, PQ_M, PQ_NBITS)
    pq.train(vectors)
    pq.add(vectors)
    pq_build = time.perf_counter() - started
    pq_recall, pq_latency = evaluate(pq, queries, exact_ids)
    results.append(
        (
            f"PQ m={PQ_M} nbits={PQ_NBITS}",
            pq_recall,
            pq_latency,
            pq_build,
            index_size(pq),
        )
    )

    # HNSW
    started = time.perf_counter()
    hnsw = faiss.IndexHNSWFlat(DIM, HNSW_M)
    hnsw.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
    hnsw.add(vectors)
    hnsw_build = time.perf_counter() - started
    for ef_search in (16, 64, 128):
        hnsw.hnsw.efSearch = ef_search
        recall, latency = evaluate(hnsw, queries, exact_ids)
        results.append(
            (
                f"HNSW efSearch={ef_search}",
                recall,
                latency,
                hnsw_build,
                index_size(hnsw),
            )
        )

    print("\n" + "=" * 92)
    print(
        f"{'方案':<22} {'recall@10':>10} {'延迟/查询':>12} "
        f"{'构建时间':>10} {'索引大小':>10}"
    )
    print("-" * 70)
    for name, recall, latency, build, size in results:
        print(
            f"{name:<22} {recall:>9.1%} {latency:>10.3f}ms "
            f"{build:>8.2f}s {size / 1024 / 1024:>8.2f}MB"
        )

    print(
        "\n说明：\n"
        "1. Flat 100% 召回但 O(N) 扫描；IVF 用 nprobe 换延迟；\n"
        "2. PQ 大幅压缩内存，但会损失精度；\n"
        "3. HNSW 是图索引，efSearch 越大 recall 越高、延迟越大；\n"
        "4. 本课设为单线程，绝对延迟不代表多线程/GPU 服务；\n"
        "5. 生产要按数据规模、内存预算、SLA 和更新频率选索引。"
    )


if __name__ == "__main__":
    main()
