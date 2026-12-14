"""Lesson 08：在线评测与 A/B —— 显著、护栏、偷看

离线指标回答“在固定评测集上谁更好”，在线评测回答“真实流量里是否值得上线”。

本课模拟一个 A/B 实验：
- A：BM25
- B：Hybrid（BM25 + Dense + RRF）
- 线上指标：任务成功率（模拟用户反馈，命中时成功率更高）
- 护栏：p95 延迟、相对成本、错误率
- 统计：绝对/相对提升、95% CI、bootstrap、双比例 z 检验、样本量
- 偷看：A/A 实验下，固定终点 vs 每 200 个样本偷看一次的假阳性率

说明：用户反馈是模拟的，重点在实验设计与统计口径，不在具体数值。

运行：
    uv run python 08_online_ab.py
"""

import hashlib
import math

import numpy as np

from dense_retrieval import QUERY_INSTRUCTION, build_or_load_index, embed_texts
from rag_common import BM25, load_chunks, load_eval, match_rank, tokenize

N_PER_ARM = 5_000
P_HIT = 0.65
P_MISS = 0.15
RRF_K = 60
ALPHA = 0.05
POWER = 0.8
LATENCY_GUARDRAIL_MS = 700
COST_GUARDRAIL = 1.3


# ---------- 统计工具 ----------
def normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def two_proportion_test(
    successes_a: int, n_a: int, successes_b: int, n_b: int
) -> tuple[float, float, float, float]:
    """返回 (p_a, p_b, 差值, 双侧 p 值)。"""
    p_a = successes_a / n_a
    p_b = successes_b / n_b
    pooled = (successes_a + successes_b) / (n_a + n_b)
    standard_error = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    if standard_error == 0:
        return p_a, p_b, p_b - p_a, 1.0
    z_value = (p_b - p_a) / standard_error
    p_value = 2 * (1 - normal_cdf(abs(z_value)))
    return p_a, p_b, p_b - p_a, p_value


def difference_ci(
    successes_a: int, n_a: int, successes_b: int, n_b: int
) -> tuple[float, float]:
    p_a = successes_a / n_a
    p_b = successes_b / n_b
    standard_error = math.sqrt(
        p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b
    )
    diff = p_b - p_a
    return diff - 1.96 * standard_error, diff + 1.96 * standard_error


def bootstrap_ci(
    outcomes_a: np.ndarray,
    outcomes_b: np.ndarray,
    rng: np.random.Generator,
    replicates: int = 1_000,
) -> tuple[float, float]:
    differences = np.empty(replicates, dtype=np.float32)
    for index in range(replicates):
        sample_a = rng.choice(outcomes_a, size=len(outcomes_a), replace=True)
        sample_b = rng.choice(outcomes_b, size=len(outcomes_b), replace=True)
        differences[index] = sample_b.mean() - sample_a.mean()
    return (
        float(np.percentile(differences, 2.5)),
        float(np.percentile(differences, 97.5)),
    )


def sample_size_per_arm(
    baseline: float, delta: float, alpha: float = ALPHA, power: float = POWER
) -> int:
    p1 = baseline
    p2 = baseline + delta
    p_bar = (p1 + p2) / 2
    z_alpha = 1.959964
    z_beta = 0.841621
    numerator = (
        z_alpha * math.sqrt(2 * p_bar * (1 - p_bar))
        + z_beta * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    ) ** 2
    return math.ceil(numerator / delta**2)


def srm_p_value(n_a: int, n_b: int) -> float:
    """样本比例失衡（SRM）检验，df=1 卡方的生存函数。"""
    total = n_a + n_b
    expected = total / 2
    chi_square = (
        (n_a - expected) ** 2 + (n_b - expected) ** 2
    ) / expected
    return math.erfc(math.sqrt(chi_square / 2))


def hash_assign(user_id: int, salt: str = "exp-2026-01") -> str:
    digest = hashlib.sha256(f"{salt}:{user_id}".encode("utf-8")).hexdigest()
    return "A" if int(digest[:8], 16) % 2 == 0 else "B"


# ---------- 离线命中率 ----------
def offline_hit_rates(
    chunks: list[dict], eval_set: list[dict], vectors: np.ndarray
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    bm25 = BM25(
        [tokenize(chunk["text"]) + tokenize(chunk["heading"]) for chunk in chunks]
    )
    query_vectors = {
        item["query"]: embed_texts([QUERY_INSTRUCTION + item["query"]])[0]
        for item in eval_set
    }

    hits_a = []
    hits_b = []
    details = []

    for item in eval_set:
        bm25_ranked = bm25.top_k(item["query"], len(chunks))
        rank_a = match_rank(bm25_ranked, chunks, item)

        dense_scores = vectors @ query_vectors[item["query"]]
        dense_order = np.argsort(-dense_scores)[:20]
        dense_ranked = [
            (float(dense_scores[index]), int(index)) for index in dense_order
        ]
        bm25_candidates = bm25.top_k(item["query"], 20)

        scores: dict[int, float] = {}
        for ranked, weight in [(bm25_candidates, 2.0), (dense_ranked, 1.0)]:
            for rank, (_, index) in enumerate(ranked, 1):
                scores[index] = scores.get(index, 0.0) + weight / (RRF_K + rank)
        hybrid_ranked = sorted(
            scores.items(), key=lambda pair: pair[1], reverse=True
        )
        hybrid_ranked = [(score, index) for index, score in hybrid_ranked]
        rank_b = match_rank(hybrid_ranked, chunks, item)

        hit_a = rank_a is not None and rank_a <= 4
        hit_b = rank_b is not None and rank_b <= 4
        hits_a.append(hit_a)
        hits_b.append(hit_b)
        details.append(
            {
                "query": item["query"],
                "rank_a": rank_a,
                "rank_b": rank_b,
                "hit_a": hit_a,
                "hit_b": hit_b,
            }
        )

    return np.asarray(hits_a, dtype=bool), np.asarray(hits_b, dtype=bool), details


# ---------- 模拟实验 ----------
def simulate_experiment(
    hits_a: np.ndarray, hits_b: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    query_count = len(hits_a)

    def arm(hits: np.ndarray) -> np.ndarray:
        sampled = rng.integers(0, query_count, size=N_PER_ARM)
        probabilities = np.where(hits[sampled], P_HIT, P_MISS)
        return rng.binomial(1, probabilities)

    return arm(hits_a), arm(hits_b)


def peeking_experiment(
    rng: np.random.Generator,
    experiments: int = 300,
    n_per_arm: int = 2_000,
    looks: int = 10,
    true_rate: float = 0.6,
) -> tuple[float, float]:
    """A/A 实验：固定终点 vs 每 n/looks 个样本偷看一次。"""
    fixed_significant = 0
    peek_significant = 0

    for _ in range(experiments):
        outcomes_a = rng.binomial(1, true_rate, size=n_per_arm)
        outcomes_b = rng.binomial(1, true_rate, size=n_per_arm)
        any_significant = False
        final_p = 1.0

        for look in range(1, looks + 1):
            sample_count = look * n_per_arm // looks
            _, _, _, p_value = two_proportion_test(
                int(outcomes_a[:sample_count].sum()),
                sample_count,
                int(outcomes_b[:sample_count].sum()),
                sample_count,
            )
            if p_value < ALPHA:
                any_significant = True
            final_p = p_value

        fixed_significant += final_p < ALPHA
        peek_significant += any_significant

    return fixed_significant / experiments, peek_significant / experiments


# ---------- 主流程 ----------
def main() -> None:
    rng = np.random.default_rng(2026)
    chunks = load_chunks()
    eval_set = load_eval()
    vectors = build_or_load_index(chunks)

    hits_a, hits_b, details = offline_hit_rates(chunks, eval_set, vectors)
    print("=" * 86)
    print("1. 离线指标（16 条查询，hit@4）")
    print("=" * 86)
    print(f"  A = BM25   hit@4 = {hits_a.mean():.1%}")
    print(f"  B = Hybrid hit@4 = {hits_b.mean():.1%}")
    changed = [row for row in details if row["hit_a"] != row["hit_b"]]
    print(f"  命中结果不同的查询：{len(changed)} 条")
    for row in changed:
        print(
            f"    - {row['query']}  "
            f"BM25={row['rank_a']} Hybrid={row['rank_b']}"
        )

    # 2. 模拟 A/B 流量
    outcomes_a, outcomes_b = simulate_experiment(hits_a, hits_b, rng)
    successes_a = int(outcomes_a.sum())
    successes_b = int(outcomes_b.sum())
    p_a, p_b, diff, p_value = two_proportion_test(
        successes_a, N_PER_ARM, successes_b, N_PER_ARM
    )
    ci_low, ci_high = difference_ci(
        successes_a, N_PER_ARM, successes_b, N_PER_ARM
    )
    boot_low, boot_high = bootstrap_ci(outcomes_a, outcomes_b, rng)

    print("\n" + "=" * 86)
    print(f"2. 在线 A/B（每臂 {N_PER_ARM:,} 次曝光，模拟用户反馈）")
    print("=" * 86)
    print(f"{'指标':<20} {'A = BM25':>12} {'B = Hybrid':>12}")
    print("-" * 48)
    print(
        f"{'任务成功率':<20} {p_a:>11.2%} {p_b:>11.2%}"
    )
    print(
        f"{'成功数':<20} {successes_a:>11,} {successes_b:>11,}"
    )
    print(
        f"\n绝对提升：{diff:+.2%}  "
        f"相对提升：{diff / p_a:+.1%}"
    )
    print(
        f"95% CI（正态近似）：[{ci_low:+.2%}, {ci_high:+.2%}]"
    )
    print(
        f"95% CI（bootstrap）：[{boot_low:+.2%}, {boot_high:+.2%}]"
    )
    print(f"双侧 p 值：{p_value:.4f}")

    # 3. SRM / 分流检查
    assignments = [hash_assign(user_id) for user_id in range(N_PER_ARM * 2)]
    count_a = assignments.count("A")
    count_b = assignments.count("B")
    srm_p = srm_p_value(count_a, count_b)
    print("\n" + "=" * 86)
    print("3. 分流检查")
    print("=" * 86)
    print(f"  哈希分流：A={count_a:,} B={count_b:,}")
    print(f"  SRM p 值：{srm_p:.3f}（p<0.001 视为分流异常）")
    print(
        "  结论：分流正常" if srm_p >= 0.001 else "  结论：分流异常，先查实验配置"
    )

    # 4. 护栏
    latency_a = rng.normal(520, 60, size=N_PER_ARM)
    latency_b = rng.normal(535, 65, size=N_PER_ARM)
    p95_a = float(np.percentile(latency_a, 95))
    p95_b = float(np.percentile(latency_b, 95))
    error_a = 0.002
    error_b = 0.003
    cost_a = 1.0
    cost_b = 1.4

    print("\n" + "=" * 86)
    print("4. 护栏指标")
    print("=" * 86)
    print(f"{'指标':<18} {'A':>10} {'B':>10} {'阈值':>12} {'结论':>8}")
    print("-" * 62)
    print(
        f"{'p95 延迟':<18} {p95_a:>8.0f}ms {p95_b:>8.0f}ms "
        f"{LATENCY_GUARDRAIL_MS:>10}ms "
        f"{'PASS' if p95_b <= LATENCY_GUARDRAIL_MS else 'FAIL':>8}"
    )
    print(
        f"{'相对成本':<18} {cost_a:>10.1f} {cost_b:>10.1f} "
        f"{COST_GUARDRAIL:>12.1f} "
        f"{'PASS' if cost_b <= COST_GUARDRAIL else 'FAIL':>8}"
    )
    print(
        f"{'错误率':<18} {error_a:>9.2%} {error_b:>9.2%} "
        f"{0.01:>11.0%} "
        f"{'PASS' if error_b <= 0.01 else 'FAIL':>8}"
    )

    # 5. 样本量
    print("\n" + "=" * 86)
    print("5. 样本量估算（基线成功率 60%，α=0.05，power=0.8）")
    print("=" * 86)
    print(f"{'最小可检测提升':>16} {'每臂所需样本':>14}")
    print("-" * 34)
    for delta in (0.01, 0.02, 0.03, 0.05):
        required = sample_size_per_arm(0.60, delta)
        print(f"{delta:>15.0%} {required:>14,}")

    # 6. 偷看问题
    fixed_rate, peek_rate = peeking_experiment(rng)
    print("\n" + "=" * 86)
    print("6. 偷看问题（A/A 实验，真实无差异）")
    print("=" * 86)
    print(f"  固定终点判显著：{fixed_rate:.1%}")
    print(f"  每 200 个样本偷看一次判显著：{peek_rate:.1%}")
    print(
        "  结论：多次偷看会抬高假阳性率；应预先定样本量，"
        "或使用 group sequential / SPRT 等序贯方法。"
    )

    print(
        "\n总结：\n"
        "1. 离线 hit@4 只能说明检索差异，线上要看用户任务成功率；\n"
        "2. 报告绝对提升、相对提升、置信区间和 p 值，不要只报一个点估计；\n"
        "3. 统计显著不等于可以上线，还要看延迟、成本、错误率等护栏；\n"
        "4. 先做 SRM 检查，再解释指标差异；\n"
        "5. 不要反复偷看 p 值后提前停止；样本量和停止规则要预先登记。"
    )


if __name__ == "__main__":
    main()
