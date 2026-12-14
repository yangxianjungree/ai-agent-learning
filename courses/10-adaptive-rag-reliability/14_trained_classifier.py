"""Lesson 14：Adaptive-RAG 训练型复杂度分类器

Lesson 08 的分类器是手写规则和 LLM prompt。本课补上“训练型分类器”：

1. 用 qwen3 合成 A/B/C 三类训练查询（缓存到 workspace/lesson14/）
2. 抽取长度、子句数、连接词、字符 bigram 哈希特征
3. 纯 numpy 实现 softmax 回归，5 折交叉验证选 L2
4. 在 Lesson 08 的 15 条人工标注查询上做留出测试
5. 对比规则分类器、训练分类器，以及模拟的检索/LLM 成本

注意：合成训练集和人工测试集分布不同，指标只用于演示流程。

运行：
    uv run python 14_trained_classifier.py
"""

import importlib.util
import json
import math
import re
from pathlib import Path

import numpy as np

from course_utils import build_hybrid_search, parse_json, source_coverage
from dense_retrieval import build_or_load_index
from rag_common import load_chunks

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE = BASE_DIR / "workspace" / "lesson14"
TRAIN_CACHE = WORKSPACE / "training_queries.json"
LABELS = ("A", "B", "C")
HASH_DIM = 512
N_PER_CLASS = 30

SYSTEM = "你是查询复杂度数据生成器，只输出 JSON 字符串数组。 /no_think"

CLASS_DEFS = {
    "A": (
        "no_retrieval：闲聊、问候、算术、简单常识、讲笑话、翻译简单词，"
        "不需要查询内部知识库"
    ),
    "B": (
        "single_step：询问一个概念、一个事实或同一主题的几个要点，"
        "一次知识库检索足够"
    ),
    "C": (
        "multi_step：需要比较两个或多个概念、把多个子问题组合起来、"
        "涉及多个主题或多个来源、或要求最后给出方案/选型建议"
    ),
}

EXAMPLES = {
    "A": ["你好，今天心情怎么样？", "2 的平方是多少？", "讲一个程序员笑话。"],
    "B": ["BM25 的 b 参数控制什么？", "什么是 MCP？", "RAG 适合什么场景？"],
    "C": [
        "比较 BM25 和 Dense 的优缺点，并说明 Hybrid 如何结合两者。",
        "上下文超限时截断和摘要各有什么优缺点？在长对话里如何组合？",
    ],
}

MULTI_CUES = (
    "比较",
    "结合",
    "分别",
    "各自",
    "最后",
    "以及",
    "组合",
    "配合",
    "关系",
    "优缺点",
)
CLAUSE_SPLIT = re.compile(r"[，。；？！,.;?!\n]+")
ARITHMETIC = re.compile(r"[\d]+\s*[+\-*/×÷=]\s*[\d]+")


def load_lesson08():
    spec = importlib.util.spec_from_file_location(
        "adaptive08", BASE_DIR / "08_adaptive_rag.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def generate_training_data() -> list[dict]:
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    if TRAIN_CACHE.exists():
        data = json.loads(TRAIN_CACHE.read_text(encoding="utf-8"))
        if isinstance(data, list) and data:
            return data

    from course_utils import chat

    rows = []
    for label in LABELS:
        prompt = (
            f"请生成 {N_PER_CLASS} 个中文用户问题，类别是 {label}："
            f"{CLASS_DEFS[label]}。\n"
            f"参考示例：{json.dumps(EXAMPLES[label], ensure_ascii=False)}\n"
            "要求：问题要有多样性，不要编号，不要重复，不要输出任何解释。"
            "只输出 JSON 字符串数组。"
        )
        text = chat(
            [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt},
            ],
            temperature=0.8,
            max_tokens=900,
        )
        data = parse_json(text)
        if isinstance(data, dict):
            data = data.get("queries") or data.get("questions")
        if not isinstance(data, list):
            raise RuntimeError(f"{label} 类生成失败：{text[:120]}")
        for item in data:
            query = str(item).strip()
            if query:
                rows.append({"query": query, "label": label})

    TRAIN_CACHE.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return rows


def char_bigrams(text: str) -> list[str]:
    compact = re.sub(r"\s+", "", text)
    if len(compact) < 2:
        return [compact] if compact else []
    return [compact[i : i + 2] for i in range(len(compact) - 1)]


def numeric_features(query: str) -> list[float]:
    clauses = [part for part in CLAUSE_SPLIT.split(query) if part.strip()]
    return [
        len(query) / 50.0,
        len(clauses) / 3.0,
        sum(query.count(mark) for mark in ("？", "?", "，", "。", "；", ";")) / 4.0,
        sum(query.count(cue) for cue in MULTI_CUES) / 2.0,
        float("比较" in query or "对比" in query),
        float("如何" in query or "怎么" in query or "怎样" in query),
        float("分别" in query or "各自" in query),
        float(bool(ARITHMETIC.search(query))),
        float("你好" in query or "笑话" in query or "讲个" in query),
    ]


def encode_queries(queries: list[str]) -> np.ndarray:
    numeric = np.array([numeric_features(query) for query in queries], dtype=np.float64)
    hashed = np.zeros((len(queries), HASH_DIM), dtype=np.float64)
    for row, query in enumerate(queries):
        for bigram in char_bigrams(query):
            bucket = hash(bigram) % HASH_DIM
            hashed[row, bucket] += 1.0
        norm = np.linalg.norm(hashed[row])
        if norm > 0:
            hashed[row] /= norm
    return np.hstack([numeric, hashed])


def label_to_index(label: str) -> int:
    return LABELS.index(label)


class Standardizer:
    def __init__(self) -> None:
        self.mean = None
        self.std = None

    def fit(self, matrix: np.ndarray) -> "Standardizer":
        self.mean = matrix.mean(axis=0)
        self.std = matrix.std(axis=0)
        self.std[self.std < 1e-8] = 1.0
        return self

    def transform(self, matrix: np.ndarray) -> np.ndarray:
        return (matrix - self.mean) / self.std


def one_hot(labels: list[str]) -> np.ndarray:
    targets = np.zeros((len(labels), len(LABELS)))
    for row, label in enumerate(labels):
        targets[row, label_to_index(label)] = 1.0
    return targets


def train_softmax(
    features: np.ndarray,
    labels: list[str],
    l2: float = 0.01,
    epochs: int = 400,
    lr: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    n_samples, n_features = features.shape
    weights = np.zeros((n_features, len(LABELS)))
    bias = np.zeros(len(LABELS))
    targets = one_hot(labels)

    for _ in range(epochs):
        logits = features @ weights + bias
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        grad = (probs - targets) / n_samples
        weights -= lr * (features.T @ grad + l2 * weights)
        bias -= lr * grad.sum(axis=0)
    return weights, bias


def predict(
    features: np.ndarray, weights: np.ndarray, bias: np.ndarray
) -> list[str]:
    logits = features @ weights + bias
    return [LABELS[index] for index in logits.argmax(axis=1)]


def stratified_folds(labels: list[str], n_folds: int = 5) -> list[list[int]]:
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for label in LABELS:
        indices = [index for index, value in enumerate(labels) if value == label]
        for offset, index in enumerate(indices):
            folds[offset % n_folds].append(index)
    return folds


def cross_validate(
    features: np.ndarray, labels: list[str], l2_values: list[float]
) -> dict[float, float]:
    folds = stratified_folds(labels)
    results = {}
    for l2 in l2_values:
        correct = 0
        for fold_index, validation in enumerate(folds):
            train_indices = [
                index
                for other, fold in enumerate(folds)
                if other != fold_index
                for index in fold
            ]
            standardizer = Standardizer().fit(features[train_indices])
            train_x = standardizer.transform(features[train_indices])
            val_x = standardizer.transform(features[validation])
            weights, bias = train_softmax(
                train_x, [labels[index] for index in train_indices], l2=l2
            )
            predictions = predict(val_x, weights, bias)
            correct += sum(
                prediction == labels[index]
                for prediction, index in zip(predictions, validation)
            )
        results[l2] = correct / len(labels)
    return results


def classification_report(
    y_true: list[str], y_pred: list[str]
) -> dict[str, float]:
    accuracy = sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true)
    per_class = []
    for label in LABELS:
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
        per_class.append(
            {
                "label": label,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": tp + fn,
            }
        )
    macro_f1 = sum(row["f1"] for row in per_class) / len(per_class)
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class": per_class,
    }


def main() -> None:
    lesson08 = load_lesson08()
    test_queries = lesson08.QUERIES

    print("生成/加载合成训练集...")
    train_rows = generate_training_data()
    train_x_raw = encode_queries([row["query"] for row in train_rows])
    train_labels = [row["label"] for row in train_rows]
    print(
        f"训练集：{len(train_rows)} 条（"
        + " / ".join(
            f"{label} {train_labels.count(label)}" for label in LABELS
        )
        + f"），特征维度 {train_x_raw.shape[1]}"
    )

    l2_values = [0.0001, 0.001, 0.01, 0.1, 1.0]
    cv_results = cross_validate(train_x_raw, train_labels, l2_values)
    print("\n5 折交叉验证（合成训练集）：")
    for l2 in l2_values:
        print(f"  L2={l2:<7} 验证准确率={cv_results[l2]:.1%}")
    best_l2 = max(l2_values, key=lambda value: cv_results[value])

    standardizer = Standardizer().fit(train_x_raw)
    train_x = standardizer.transform(train_x_raw)
    weights, bias = train_softmax(train_x, train_labels, l2=best_l2)

    test_texts = [item["query"] for item in test_queries]
    test_labels = [item["label"] for item in test_queries]
    test_x = standardizer.transform(encode_queries(test_texts))
    trained_predictions = predict(test_x, weights, bias)
    rule_predictions = [lesson08.rule_classify(text) for text in test_texts]

    print("\n" + "=" * 88)
    print(f"留出测试集（Lesson 08 人工标注 {len(test_queries)} 条，L2={best_l2}）")
    print("=" * 88)
    trained_report = classification_report(test_labels, trained_predictions)
    rule_report = classification_report(test_labels, rule_predictions)
    print(
        f"  训练分类器：准确率 {trained_report['accuracy']:.1%}  "
        f"macro-F1 {trained_report['macro_f1']:.3f}"
    )
    print(
        f"  规则分类器：准确率 {rule_report['accuracy']:.1%}  "
        f"macro-F1 {rule_report['macro_f1']:.3f}"
    )
    print("\n训练分类器逐类指标：")
    for row in trained_report["per_class"]:
        print(
            f"  {row['label']}  P={row['precision']:.2f} "
            f"R={row['recall']:.2f} F1={row['f1']:.2f} n={row['support']}"
        )
    print("\n混淆矩阵（行=真实，列=预测）：")
    print("      " + " ".join(f"{label:>4}" for label in LABELS))
    for true_label in LABELS:
        counts = [
            sum(
                t == true_label and p == pred_label
                for t, p in zip(test_labels, trained_predictions)
            )
            for pred_label in LABELS
        ]
        print(f"  {true_label}   " + " ".join(f"{count:>4}" for count in counts))

    print("\n逐条分类：")
    for item, rule_pred, trained_pred in zip(
        test_queries, rule_predictions, trained_predictions
    ):
        mark = "✓" if trained_pred == item["label"] else "✗"
        print(
            f"  {mark} 标签={item['label']} 规则={rule_pred} "
            f"训练={trained_pred}  {item['query'][:46]}"
        )

    # 模拟下游成本与覆盖率：A 不检索，B 检索 1 次，C 检索 3 次
    chunks = load_chunks()
    vectors = build_or_load_index(chunks)
    search = build_hybrid_search(chunks, vectors)
    decompositions = lesson08.load_decompositions()

    def simulate(predictions: list[str]) -> dict:
        coverage_values = []
        retrieval_calls = 0
        decomposition_calls = 0
        for item, predicate in zip(test_queries, predictions):
            expected = set(item["sources"])
            indices: list[int] = []
            if predicate == "B":
                indices = search(item["query"], lesson08.SINGLE_K)
                retrieval_calls += 1
            elif predicate == "C":
                sub_queries = lesson08.decompose(item["query"], decompositions)
                decomposition_calls += 1
                index_lists = [
                    search(sub_query, lesson08.SUB_K) for sub_query in sub_queries
                ]
                retrieval_calls += len(sub_queries)
                indices = lesson08.merge_indices(
                    index_lists, lesson08.MERGED_K
                )
            if expected:
                coverage_values.append(
                    source_coverage(indices, chunks, expected)
                )
        return {
            "coverage": sum(coverage_values) / len(coverage_values),
            "retrieval_calls": retrieval_calls / len(test_queries),
            "decomposition_calls": decomposition_calls / len(test_queries),
        }

    rule_cost = simulate(rule_predictions)
    trained_cost = simulate(trained_predictions)
    always_cost = {"coverage": 0.0, "retrieval_calls": 1.0, "decomposition_calls": 0.0}
    always_coverage = [
        source_coverage(
            search(item["query"], lesson08.SINGLE_K),
            chunks,
            set(item["sources"]),
        )
        for item in test_queries
        if item["sources"]
    ]
    always_cost["coverage"] = sum(always_coverage) / len(always_coverage)

    print("\n" + "=" * 88)
    print("下游策略对比（测试集 15 条）")
    print("=" * 88)
    print(
        f"{'策略':<14} {'分类准确率':>10} {'覆盖率':>8} "
        f"{'平均检索':>8} {'分解 LLM 调用':>12}"
    )
    print("-" * 64)
    rows = [
        ("Always single", None, always_cost),
        ("规则分类器", rule_report["accuracy"], rule_cost),
        ("训练分类器", trained_report["accuracy"], trained_cost),
    ]
    for name, accuracy, cost in rows:
        accuracy_text = "—" if accuracy is None else f"{accuracy:.1%}"
        print(
            f"{name:<14} {accuracy_text:>10} {cost['coverage']:>7.1%} "
            f"{cost['retrieval_calls']:>8.2f} {cost['decomposition_calls']:>12.2f}"
        )

    print(
        "\n说明：\n"
        "1. 训练分类器需要标注数据；本课用 qwen3 合成训练集，人工查询做留出测试；\n"
        "2. 合成数据与真实分布不同，交叉验证分数不能代表线上效果；\n"
        "3. 字符 bigram + 数值特征 + softmax 回归是小数据下的基线；\n"
        "4. 测试集只有 15 条，准确率波动会很大，应扩充人工标注并看混淆矩阵；\n"
        "5. 分类错误会直接改变检索成本/覆盖率，需要与业务阈值一起评估。"
    )


if __name__ == "__main__":
    main()
