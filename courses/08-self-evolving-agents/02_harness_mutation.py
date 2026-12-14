"""Lesson 02：harness 变异 —— 提案 → 评测 → 接受/拒绝

把检索配置当成 harness：
    {"retriever": "bm25"}  /  {"retriever": "hybrid", "rrf_weights": [2,1]}

流程：
1. 评测 baseline，保存为 harness v1
2. 评测三个候选变异
3. MRR 更高才接受，写入父版本；否则作为 rejected 记录
4. 打印最终版本和血缘

运行：
    uv run python 02_harness_mutation.py
"""

from pathlib import Path

from artifact_store import ArtifactStore, show_record
from harness_eval import evaluate_config

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE = BASE_DIR / "workspace" / "lesson02"

BASELINE = {"retriever": "bm25", "top_k": 4}
CANDIDATES = [
    ("dense", {"retriever": "dense", "top_k": 6}),
    ("hybrid-2:1", {"retriever": "hybrid", "top_k": 6, "rrf_weights": [2, 1]}),
    ("hybrid-1:2", {"retriever": "hybrid", "top_k": 6, "rrf_weights": [1, 2]}),
]


def main() -> None:
    store = ArtifactStore(WORKSPACE / "artifacts")

    baseline_metrics = evaluate_config(BASELINE)
    current = store.save(
        "harness",
        BASELINE,
        evidence={"stage": "baseline", "metrics": baseline_metrics},
        cost={"eval_queries": baseline_metrics["queries"]},
    )

    print("=" * 78)
    print("baseline harness")
    print("=" * 78)
    show_record(current)
    print(f"  metrics: {baseline_metrics}")

    rows = []
    for name, config in CANDIDATES:
        metrics = evaluate_config(config)
        rows.append((name, config, metrics))

    print("\n" + "=" * 78)
    print("候选变异评测")
    print("=" * 78)
    print(f"{'候选':<14} {'hit@1':>7} {'hit@4':>7} {'MRR':>7}")
    print("-" * 78)
    for name, _, metrics in rows:
        print(
            f"{name:<14} {metrics['hit@1']:>6.1%} "
            f"{metrics['hit@4']:>6.1%} {metrics['MRR']:>7.3f}"
        )

    best_name, best_config, best_metrics = max(
        rows, key=lambda row: row[2]["MRR"]
    )
    print(f"\n最佳候选：{best_name}")

    if best_metrics["MRR"] > baseline_metrics["MRR"]:
        accepted = store.save(
            "harness",
            best_config,
            parent=current["version"],
            evidence={
                "stage": "accepted_mutation",
                "candidate": best_name,
                "metrics": best_metrics,
                "baseline_mrr": baseline_metrics["MRR"],
            },
            cost={"eval_queries": best_metrics["queries"]},
        )
        print(f"接受变异 → {accepted['version']}")
    else:
        accepted = None
        print("没有候选超过 baseline，拒绝全部变异。")

    for name, config, metrics in rows:
        if accepted and config == accepted["content"]:
            continue
        store.save(
            "harness-rejected",
            config,
            parent=current["version"],
            evidence={"candidate": name, "metrics": metrics},
            accepted=False,
        )

    print("\n" + "=" * 78)
    print("当前 harness 血缘")
    print("=" * 78)
    active = accepted or current
    for record in store.lineage(active["version"]):
        show_record(record)
        print("-" * 78)

    print("audit：")
    for record in store.list("harness"):
        print(f"  accepted  {record['version']}  parent={record.get('parent')}")
    for record in store.list("harness-rejected"):
        print(f"  rejected  {record['version']}  parent={record.get('parent')}")

    print(
        "\n说明：\n"
        "1. 变异本身不直接生效，必须先过评测；\n"
        "2. 被拒绝的候选也保留证据，方便复盘；\n"
        "3. 接受后新版本指向父版本，可随时回滚；\n"
        "4. 本课变异的是检索 harness，不是模型权重。"
    )


if __name__ == "__main__":
    main()
