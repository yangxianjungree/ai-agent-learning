"""Lesson 03：评测回归门禁

用固定评测集计算检索指标，和基线比较：
- 首次运行生成 eval_baseline.json
- 之后每次运行：hit@4 或 MRR 下降超过阈值 → 退出码 1

模拟回归：
    uv run python 03_regression_gate.py --simulate-regression

正常运行：
    uv run python 03_regression_gate.py
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from rag_common import (
    BM25,
    load_chunks,
    load_eval,
    match_rank,
    tokenize,
)

BASE_DIR = Path(__file__).resolve().parent
BASELINE_PATH = BASE_DIR / "eval_baseline.json"
REPORT_PATH = BASE_DIR / "eval_report.json"

HIT4_DROP_LIMIT = 0.02
MRR_DROP_LIMIT = 0.02


def evaluate(chunks: list[dict], broken: bool = False) -> dict:
    """broken=True 时故意按语料顺序返回，模拟一次检索回归。"""
    index = BM25(
        [tokenize(c["text"]) + tokenize(c["heading"]) for c in chunks]
    )
    eval_set = load_eval()
    hit1 = hit4 = 0
    mrr = 0.0
    for item in eval_set:
        if broken:
            ranked = [(0.0, i) for i in range(len(chunks))]
        else:
            ranked = index.top_k(item["query"], len(chunks))
        rank = match_rank(ranked, chunks, item)
        if rank:
            hit1 += rank == 1
            hit4 += rank <= 4
            mrr += 1.0 / rank
    n = len(eval_set)
    return {
        "queries": n,
        "hit@1": hit1 / n,
        "hit@4": hit4 / n,
        "MRR": mrr / n,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulate-regression", action="store_true")
    args = parser.parse_args()

    chunks = load_chunks()
    chunking = (
        "故意坏掉的检索器（模拟回归）"
        if args.simulate_regression
        else "标题分块"
    )
    current = evaluate(chunks, broken=args.simulate_regression)

    print("=" * 74)
    print("评测回归门禁")
    print("=" * 74)
    print(f"分块配置：{chunking}")
    print(
        f"当前指标：hit@1={current['hit@1']:.1%}  "
        f"hit@4={current['hit@4']:.1%}  MRR={current['MRR']:.3f}"
    )

    if not BASELINE_PATH.exists():
        BASELINE_PATH.write_text(
            json.dumps(
                {
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                    "chunking": "标题分块",
                    "metrics": current,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\n未找到基线，已写入：{BASELINE_PATH.name}")
        print("结果：PASS（基线已创建）")
        return

    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    base_metrics = baseline["metrics"]
    print(
        f"基线指标：hit@1={base_metrics['hit@1']:.1%}  "
        f"hit@4={base_metrics['hit@4']:.1%}  MRR={base_metrics['MRR']:.3f}"
    )

    hit4_drop = base_metrics["hit@4"] - current["hit@4"]
    mrr_drop = base_metrics["MRR"] - current["MRR"]
    passed = hit4_drop <= HIT4_DROP_LIMIT and mrr_drop <= MRR_DROP_LIMIT

    report = {
        "checked_at": datetime.now().isoformat(timespec="seconds"),
        "chunking": chunking,
        "current": current,
        "baseline": base_metrics,
        "thresholds": {
            "hit@4_drop_limit": HIT4_DROP_LIMIT,
            "MRR_drop_limit": MRR_DROP_LIMIT,
        },
        "passed": passed,
    }
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\nhit@4 变化：{-hit4_drop:+.1%}")
    print(f"MRR 变化：  {-mrr_drop:+.3f}")
    print(f"结果：{'PASS' if passed else 'FAIL'}")
    print(f"报告：{REPORT_PATH.name}")

    if not passed:
        print("\n门禁未通过：指标回退超过阈值，应阻止合并/发布。")
        sys.exit(1)

    if args.simulate_regression:
        print("\n注意：这是模拟回归，指标未下降，门禁通过。")
    print("\n门禁通过：可以进入下一环节。")


if __name__ == "__main__":
    main()
