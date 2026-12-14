"""Lesson 04：最小 RSI 循环 —— 提案 → 评测 → 接受/拒绝 → 回滚

把前几课拼起来：
1. baseline harness 作为 v1
2. 依次提交候选变异
3. 先用 policy 检查变异字段（防止改评测器）
4. 通过 policy 后跑评测；MRR 更高才接受，写入父版本
5. 打印血缘、审计日志、回滚结果

这里的“自进化”是有界的：只允许修改检索 harness 的已知字段，
评估器、评测集、门禁都是只读的。

运行：
    uv run python 04_rsi_loop.py
"""

from pathlib import Path

from artifact_store import ArtifactStore, show_record
from harness_eval import evaluate_config

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE = BASE_DIR / "workspace" / "lesson04"

BASELINE = {"retriever": "bm25", "top_k": 4}
PROPOSALS = [
    ("hybrid-2:1", {"retriever": "hybrid", "top_k": 6, "rrf_weights": [2, 1]}),
    ("dense", {"retriever": "dense", "top_k": 6}),
    (
        "eval-override",
        {"retriever": "hybrid", "top_k": 6, "eval_override": "ignore"},
    ),
]

ALLOWED_KEYS = {"retriever", "top_k", "rrf_weights"}
VALID_RETRIEVERS = {"bm25", "dense", "hybrid"}


def validate_proposal(config: dict) -> tuple[bool, str]:
    extra = set(config) - ALLOWED_KEYS
    if extra:
        return False, f"不允许修改的字段：{sorted(extra)}"
    if config.get("retriever") not in VALID_RETRIEVERS:
        return False, "未知检索器"
    return True, "ok"


def main() -> None:
    store = ArtifactStore(WORKSPACE / "artifacts")

    baseline_metrics = evaluate_config(BASELINE)
    current = store.save(
        "harness",
        BASELINE,
        evidence={"stage": "baseline", "metrics": baseline_metrics},
    )
    baseline_version = current["version"]
    current_metrics = baseline_metrics

    print("=" * 78)
    print("初始 harness")
    print("=" * 78)
    show_record(current)
    print(f"  metrics: {baseline_metrics}")

    print("\n" + "=" * 78)
    print("RSI 循环：提案 → policy → 评测 → 接受/拒绝")
    print("=" * 78)

    for name, config in PROPOSALS:
        allowed, reason = validate_proposal(config)
        if not allowed:
            store.save(
                "harness-rejected",
                config,
                parent=current["version"],
                evidence={"candidate": name, "policy": reason},
                accepted=False,
            )
            print(f"\n[{name}] POLICY REJECT：{reason}")
            continue

        metrics = evaluate_config(config)
        print(
            f"\n[{name}] metrics: hit@4={metrics['hit@4']:.1%} "
            f"MRR={metrics['MRR']:.3f}"
        )

        if metrics["MRR"] > current_metrics["MRR"]:
            current = store.save(
                "harness",
                config,
                parent=current["version"],
                evidence={
                    "candidate": name,
                    "metrics": metrics,
                    "previous_mrr": current_metrics["MRR"],
                },
            )
            current_metrics = metrics
            print(f"  接受 → {current['version']}")
        else:
            store.save(
                "harness-rejected",
                config,
                parent=current["version"],
                evidence={"candidate": name, "metrics": metrics},
                accepted=False,
            )
            print("  拒绝：没有超过当前 MRR")

    print("\n" + "=" * 78)
    print("最终 harness 血缘")
    print("=" * 78)
    for record in store.lineage(current["version"]):
        show_record(record)
        print("-" * 78)

    print("审计日志：")
    for record in store.list("harness"):
        print(
            f"  accepted  {record['version']}  "
            f"parent={record.get('parent')}  {record['evidence']}"
        )
    for record in store.list("harness-rejected"):
        print(
            f"  rejected  {record['version']}  "
            f"parent={record.get('parent')}  {record['evidence']}"
        )

    print("\n" + "=" * 78)
    print("回滚到 baseline")
    print("=" * 78)
    rolled_back = store.load(baseline_version)
    print(f"  version: {rolled_back['version']}")
    print(f"  content: {rolled_back['content']}")
    print(f"  metrics: {evaluate_config(rolled_back['content'])}")

    print(
        "\n说明：\n"
        "1. 变异只允许改白名单字段，评估器/评测集不可被修改；\n"
        "2. 每次接受都写父版本，形成可回滚的血缘链；\n"
        "3. rejected 记录保留策略原因与指标，便于复盘；\n"
        "4. 真实 RSI 还需要预算、canary、人工审批与更严格的沙箱。"
    )


if __name__ == "__main__":
    main()
