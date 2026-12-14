"""Lesson 16：主动学习——有限标注预算下怎么选样本

场景：A/B/C 查询复杂度分类器需要人工标注，但标注预算有限。
本课用 qwen3 合成约 102 条池样本（请求 40/类），留出 45 条测试集，
比较三种选样策略在标注预算 6/12/18/24 下的测试准确率：

1. Random：随机选
2. Uncertainty：熵最大（模型最不确定）的样本优先
3. Diversity：与已选样本最不相似（max-min 距离）的样本优先

特征与 softmax 回归复用 Lesson 14；每个策略跑 5 个随机种子取均值和标准差。
注意：池标签是合成的，只用于演示主动学习流程。

运行：
    uv run python 16_active_learning.py
"""

import importlib.util
import json
import random
import zlib
from pathlib import Path

import numpy as np

from course_utils import chat, parse_json
from rag_common import BASE_DIR

BASE_DIR_ = Path(__file__).resolve().parent
WORKSPACE = BASE_DIR_ / "workspace" / "lesson16"
POOL_CACHE = WORKSPACE / "pool.json"
N_PER_CLASS = 40
TEST_PER_CLASS = 15
BUDGETS = [6, 12, 18, 24]
SEEDS = [0, 1, 2, 3, 4]
L2 = 0.01

GENERATE_SYSTEM = "你是查询复杂度数据生成器，只输出 JSON 字符串数组。 /no_think"


def load_lesson14():
    spec = importlib.util.spec_from_file_location(
        "adaptive14", BASE_DIR_ / "14_trained_classifier.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def generate_pool(lesson14) -> list[dict]:
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    if POOL_CACHE.exists():
        rows = json.loads(POOL_CACHE.read_text(encoding="utf-8"))
        if len(rows) >= 90:
            return rows

    rows: list[dict] = []
    seen: set[str] = set()
    for label in lesson14.LABELS:
        prompt = (
            f"请生成 {N_PER_CLASS} 个中文用户问题，类别是 {label}："
            f"{lesson14.CLASS_DEFS[label]}。\n"
            f"参考示例：{json.dumps(lesson14.EXAMPLES[label], ensure_ascii=False)}\n"
            "要求：问题要有多样性，不要编号，不要重复，不要输出解释。"
            "只输出 JSON 字符串数组。"
        )
        text = chat(
            [
                {"role": "system", "content": GENERATE_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            temperature=0.8,
            max_tokens=1600,
        )
        data = parse_json(text)
        if isinstance(data, dict):
            data = data.get("queries") or data.get("questions")
        if not isinstance(data, list):
            raise RuntimeError(f"{label} 类生成失败：{text[:120]}")
        for item in data:
            query = str(item).strip()
            if query and query not in seen:
                seen.add(query)
                rows.append({"query": query, "label": label})

    if any(sum(r["label"] == label for r in rows) < 25 for label in lesson14.LABELS):
        raise RuntimeError(f"生成样本不足：{len(rows)}")
    POOL_CACHE.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return rows


def encode_stable(lesson14, queries: list[str]) -> np.ndarray:
    numeric = np.array(
        [lesson14.numeric_features(query) for query in queries], dtype=np.float64
    )
    hashed = np.zeros((len(queries), lesson14.HASH_DIM), dtype=np.float64)
    for row, query in enumerate(queries):
        for bigram in lesson14.char_bigrams(query):
            bucket = zlib.crc32(bigram.encode("utf-8")) % lesson14.HASH_DIM
            hashed[row, bucket] += 1.0
        norm = np.linalg.norm(hashed[row])
        if norm > 0:
            hashed[row] /= norm
    return np.hstack([numeric, hashed])


def entropy(probs: np.ndarray) -> np.ndarray:
    clipped = np.clip(probs, 1e-12, 1.0)
    return -(probs * np.log(clipped)).sum(axis=1)


def softmax_probs(
    x: np.ndarray, weights: np.ndarray, bias: np.ndarray
) -> np.ndarray:
    logits = x @ weights + bias
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def select_batch(
    strategy: str,
    unlabeled: list[int],
    probs: np.ndarray,
    selected_x: np.ndarray,
    pool_x: np.ndarray,
    batch_size: int,
    rng: random.Random,
) -> list[int]:
    if strategy == "Random":
        return rng.sample(unlabeled, min(batch_size, len(unlabeled)))
    if strategy == "Uncertainty":
        scores = entropy(probs)
        ranked = sorted(unlabeled, key=lambda idx: (-scores[idx], rng.random()))
        return ranked[:batch_size]
    # Diversity：每次选与已选样本最小余弦相似度最小的点
    def normalize_rows(matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.clip(norms, 1e-12, None)

    pool_norm = normalize_rows(pool_x)
    chosen = []
    current = list(normalize_rows(selected_x)) if len(selected_x) else []
    remaining = list(unlabeled)
    while remaining and len(chosen) < batch_size:
        best_index = remaining[0]
        best_distance = -1e9
        for idx in remaining:
            vector = pool_norm[idx]
            max_similarity = (
                max(float(vector @ existing) for existing in current)
                if current
                else 0.0
            )
            distance = 1.0 - max_similarity
            if distance > best_distance:
                best_distance = distance
                best_index = idx
        chosen.append(best_index)
        remaining.remove(best_index)
        current.append(pool_norm[best_index])
    return chosen


def run_strategy(
    lesson14,
    strategy: str,
    pool_x: np.ndarray,
    pool_labels: list[str],
    test_x: np.ndarray,
    test_labels: list[str],
    seed: int,
) -> dict[int, float]:
    rng = random.Random(seed)
    by_label = {
        label: [idx for idx, value in enumerate(pool_labels) if value == label]
        for label in lesson14.LABELS
    }
    labeled = []
    for label in lesson14.LABELS:
        labeled.extend(rng.sample(by_label[label], 2))
    unlabeled = [idx for idx in range(len(pool_labels)) if idx not in set(labeled)]

    results = {}
    for budget in BUDGETS:
        while len(labeled) < budget and unlabeled:
            batch_size = min(3, len(unlabeled), budget - len(labeled))
            standardizer = lesson14.Standardizer().fit(pool_x[labeled])
            train_x = standardizer.transform(pool_x[labeled])
            weights, bias = lesson14.train_softmax(
                train_x,
                [pool_labels[idx] for idx in labeled],
                l2=L2,
            )
            all_x = standardizer.transform(pool_x)
            probs = softmax_probs(all_x, weights, bias)
            chosen = select_batch(
                strategy,
                unlabeled,
                probs,
                all_x[labeled],
                all_x,
                batch_size,
                rng,
            )
            for idx in chosen:
                labeled.append(idx)
                unlabeled.remove(idx)

        standardizer = lesson14.Standardizer().fit(pool_x[labeled])
        train_x = standardizer.transform(pool_x[labeled])
        weights, bias = lesson14.train_softmax(
            train_x,
            [pool_labels[idx] for idx in labeled],
            l2=L2,
        )
        predictions = lesson14.predict(
            standardizer.transform(test_x), weights, bias
        )
        accuracy = sum(
            a == b for a, b in zip(test_labels, predictions)
        ) / len(test_labels)
        results[budget] = accuracy
    return results


def main() -> None:
    lesson14 = load_lesson14()
    print("生成/加载主动学习池...")
    rows = generate_pool(lesson14)
    print(f"池样本：{len(rows)} 条")

    # 每类留出固定 15 条作为测试集，其余作为未标注池
    rng = random.Random(2026)
    test_rows: list[dict] = []
    pool_rows: list[dict] = []
    for label in lesson14.LABELS:
        class_rows = [row for row in rows if row["label"] == label]
        rng.shuffle(class_rows)
        test_rows.extend(class_rows[:TEST_PER_CLASS])
        pool_rows.extend(class_rows[TEST_PER_CLASS:])
    rng.shuffle(pool_rows)

    pool_x = encode_stable(lesson14, [row["query"] for row in pool_rows])
    pool_labels = [row["label"] for row in pool_rows]
    test_x = encode_stable(lesson14, [row["query"] for row in test_rows])
    test_labels = [row["label"] for row in test_rows]
    print(
        f"未标注池：{len(pool_rows)} 条；测试集：{len(test_rows)} 条；"
        f"特征维度：{pool_x.shape[1]}"
    )

    strategies = ["Random", "Uncertainty", "Diversity"]
    raw: dict[str, dict[int, list[float]]] = {
        name: {budget: [] for budget in BUDGETS} for name in strategies
    }
    for name in strategies:
        for seed in SEEDS:
            results = run_strategy(
                lesson14,
                name,
                pool_x,
                pool_labels,
                test_x,
                test_labels,
                seed,
            )
            for budget, accuracy in results.items():
                raw[name][budget].append(accuracy)
        print(f"  {name} 完成（{len(SEEDS)} 个种子）")

    print("\n" + "=" * 88)
    print("学习曲线（测试集 45 条，均值 ± 标准差）")
    print("=" * 88)
    header = f"{'策略':<14}" + "".join(
        f"{'预算=' + str(budget):>18}" for budget in BUDGETS
    )
    print(header)
    print("-" * len(header))
    for name in strategies:
        cells = []
        for budget in BUDGETS:
            values = raw[name][budget]
            mean = sum(values) / len(values)
            variance = sum((v - mean) ** 2 for v in values) / len(values)
            cells.append(f"{mean:>9.1%} ± {variance ** 0.5:.1%}")
        print(f"{name:<14}" + "".join(f"{cell:>18}" for cell in cells))

    print("\n每个预算的最优策略：")
    for budget in BUDGETS:
        means = {
            name: sum(raw[name][budget]) / len(SEEDS) for name in strategies
        }
        best = max(means, key=means.get)
        print(
            f"  budget={budget:>2}: {best:<12} "
            + " ".join(f"{name}={means[name]:.1%}" for name in strategies)
        )

    print(
        "\n说明：\n"
        "1. 主动学习用少量标注选择最有信息量的样本，目标是更高学习效率；\n"
        "2. 不确定性采样选模型熵最大的样本，适合探索决策边界；\n"
        "3. 多样性采样避免只选相似样本，适合保持覆盖度；\n"
        "4. 初始种子、batch size、特征和噪声都会影响结论，必须多种子比较；\n"
        "5. 合成数据标签简单、类别边界清晰，真实场景需要人工标注与成本模型；\n"
        "6. 生产还要考虑标注延迟、标注者一致性、类别平衡、冷启动与漂移。"
    )


if __name__ == "__main__":
    main()
