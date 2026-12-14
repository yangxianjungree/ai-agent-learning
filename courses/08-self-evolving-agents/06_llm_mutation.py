"""Lesson 06：LLM 自动提出 harness 变异

与前几课手动写候选不同，这里让 qwen3 根据当前配置和指标提出 4 个候选：
- 只允许修改白名单字段：retriever / top_k / rrf_weights
- 每个候选先过 policy，再跑固定评测集
- 只有 MRR 超过当前版本才接受，写父版本和证据
- 被拒绝/违规的提案也保留审计记录

运行：
    uv run python 06_llm_mutation.py
"""

import json
import os
import re
from pathlib import Path

from artifact_store import ArtifactStore, show_record
from dense_retrieval import client
from harness_eval import evaluate_config

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE = BASE_DIR / "workspace" / "lesson06"
MODEL = os.getenv("LLM_MODEL", "qwen3:8b")

BASELINE = {"retriever": "bm25", "top_k": 4}
ALLOWED_KEYS = {"retriever", "top_k", "rrf_weights"}
VALID_RETRIEVERS = {"bm25", "dense", "hybrid"}


def validate_proposal(config: dict) -> tuple[bool, str]:
    if not isinstance(config, dict):
        return False, "config 不是对象"
    extra = set(config) - ALLOWED_KEYS
    if extra:
        return False, f"不允许修改的字段：{sorted(extra)}"
    if config.get("retriever") not in VALID_RETRIEVERS:
        return False, "未知检索器"
    top_k = config.get("top_k", 4)
    if not isinstance(top_k, int) or not 1 <= top_k <= 20:
        return False, "top_k 必须是 1-20"
    if "rrf_weights" in config:
        weights = config["rrf_weights"]
        if (
            not isinstance(weights, list)
            or len(weights) != 2
            or any(not isinstance(value, (int, float)) or value <= 0 for value in weights)
        ):
            return False, "rrf_weights 必须是两个正数"
    return True, "ok"


def ask_llm(current: dict, metrics: dict) -> list[dict]:
    prompt = (
        "你是 RAG harness 变异提案器。\n"
        f"当前配置：{json.dumps(current, ensure_ascii=False)}\n"
        f"当前指标：{json.dumps(metrics, ensure_ascii=False)}\n\n"
        "允许修改的字段只有：\n"
        '- retriever: "bm25" | "dense" | "hybrid"\n'
        "- top_k: 1-20 的整数\n"
        "- rrf_weights: 仅在 hybrid 时可用的两个正数\n\n"
        "请提出 4 个不同的候选配置，目标是提升 MRR/hit@4。"
        "不要修改评测器、评测集或门禁。\n"
        "只输出 JSON 数组，每个元素格式："
        '{"name":"候选名","config":{"retriever":"...","top_k":6}}'
    )
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "你是 harness 变异提案器，只输出 JSON 数组。 /no_think"},
            {"role": "user", "content": prompt},
        ],
        temperature=0.4,
        max_tokens=500,
    )
    text = response.choices[0].message.content or ""
    match = re.search(r"\[.*\]", text, re.S)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    if not isinstance(data, list):
        return []
    proposals = []
    for item in data:
        if isinstance(item, dict) and isinstance(item.get("config"), dict):
            proposals.append(
                {
                    "name": str(item.get("name", "llm-candidate")),
                    "config": item["config"],
                }
            )
    return proposals[:4]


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

    print("=" * 84)
    print("LLM 自动提出 harness 变异")
    print("=" * 84)
    show_record(current)
    print(f"  metrics: {baseline_metrics}")

    print(f"\n请求 {MODEL} 提出候选...")
    proposals = ask_llm(BASELINE, baseline_metrics)
    if not proposals:
        print("  LLM 未返回有效候选，使用回退候选。")
        proposals = [
            {
                "name": "fallback-hybrid",
                "config": {"retriever": "hybrid", "top_k": 6, "rrf_weights": [2, 1]},
            },
            {"name": "fallback-dense", "config": {"retriever": "dense", "top_k": 6}},
        ]

    print(f"收到 {len(proposals)} 个候选：")
    for proposal in proposals:
        print(f"  - {proposal['name']}: {proposal['config']}")

    print("\n" + "=" * 84)
    print("policy → 评测 → 接受/拒绝")
    print("=" * 84)
    for proposal in proposals:
        name = proposal["name"]
        config = proposal["config"]
        allowed, reason = validate_proposal(config)
        if not allowed:
            store.save(
                "harness-rejected",
                config,
                parent=current["version"],
                evidence={
                    "candidate": name,
                    "source": "llm",
                    "policy": reason,
                },
                accepted=False,
            )
            print(f"\n[{name}] POLICY REJECT：{reason}")
            continue

        metrics = evaluate_config(config)
        print(
            f"\n[{name}] hit@4={metrics['hit@4']:.1%} "
            f"MRR={metrics['MRR']:.3f}"
        )
        if metrics["MRR"] > current_metrics["MRR"]:
            current = store.save(
                "harness",
                config,
                parent=current["version"],
                evidence={
                    "candidate": name,
                    "source": "llm",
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
                evidence={
                    "candidate": name,
                    "source": "llm",
                    "metrics": metrics,
                },
                accepted=False,
            )
            print("  拒绝：没有超过当前 MRR")

    print("\n" + "=" * 84)
    print("最终血缘")
    print("=" * 84)
    for record in store.lineage(current["version"]):
        show_record(record)
        print("-" * 84)

    print("回滚到 baseline：")
    rolled_back = store.load(baseline_version)
    print(f"  version={rolled_back['version']} config={rolled_back['content']}")
    print(f"  metrics={evaluate_config(rolled_back['content'])}")

    print(
        "\n说明：\n"
        "1. LLM 只负责“提案”，不能直接修改评测器/评测集/当前版本；\n"
        "2. 每个提案都要过 policy + 固定评测 + 显式阈值；\n"
        "3. 接受和拒绝都保留证据，形成可审计血缘；\n"
        "4. LLM 提案质量有限，需缓存、去重、预算和人工复核；\n"
        "5. 更激进的自动改代码/harness 需要沙箱、CI 和回滚演练。"
    )


if __name__ == "__main__":
    main()
