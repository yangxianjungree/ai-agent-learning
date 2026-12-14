"""Lesson 01：版本化产物 —— content hash + lineage + evidence

RSI 的第一块基础设施：任何自我修改都必须变成可寻址、可回滚的版本。

本课保存三样东西：
- harness v1 / v2（父版本指向 v1）
- ontology schema v1
- 验证内容寻址：同样的内容重复保存得到同一个版本号

运行：
    uv run python 01_artifact_store.py
"""

from pathlib import Path

from artifact_store import ArtifactStore, show_record

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE = BASE_DIR / "workspace" / "lesson01"


def main() -> None:
    store = ArtifactStore(WORKSPACE / "artifacts")

    harness_v1 = store.save(
        "harness",
        {
            "system_prompt": "你是一个会检索的助手。",
            "tools": ["search_docs"],
            "retriever": "bm25",
        },
        evidence={"stage": "baseline", "eval": {"hit@4": 0.875}},
        cost={"tokens": 0},
    )
    print("=" * 78)
    print("harness v1")
    print("=" * 78)
    show_record(harness_v1)

    harness_v2 = store.save(
        "harness",
        {
            "system_prompt": "你是一个会检索的助手，回答必须附引用。",
            "tools": ["search_docs", "query_relations"],
            "retriever": "hybrid",
            "rrf_weights": [2, 1],
        },
        parent=harness_v1["version"],
        evidence={"stage": "mutation", "eval": {"hit@4": 0.938}},
        cost={"tokens": 1200, "eval_seconds": 3.2},
    )
    print("\n" + "=" * 78)
    print("harness v2（父版本 v1）")
    print("=" * 78)
    show_record(harness_v2)

    schema_v1 = store.save(
        "ontology-schema",
        {
            "version": 1,
            "entity_types": ["概念", "方法", "工具", "指标", "风险", "系统"],
            "relations": ["is_a", "used_for", "solves", "mitigates"],
            "domain_range": {},
        },
        evidence={"validated": True},
    )
    print("\n" + "=" * 78)
    print("ontology schema v1")
    print("=" * 78)
    show_record(schema_v1)

    duplicate = store.save(
        "harness",
        {
            "system_prompt": "你是一个会检索的助手。",
            "tools": ["search_docs"],
            "retriever": "bm25",
        },
        evidence={"stage": "duplicate"},
    )
    print("\n" + "=" * 78)
    print("内容寻址：同样内容 = 同样版本")
    print("=" * 78)
    print(f"  v1        : {harness_v1['version']}")
    print(f"  重复保存  : {duplicate['version']}")
    print(f"  是否一致  : {harness_v1['version'] == duplicate['version']}")

    print("\n" + "=" * 78)
    print("v2 的血缘链")
    print("=" * 78)
    for record in store.lineage(harness_v2["version"]):
        show_record(record)
        print("-" * 78)

    print("harness 版本列表：")
    for record in store.list("harness"):
        print(
            f"  {record['version']}  parent={record.get('parent')}  "
            f"accepted={record['accepted']}"
        )

    print(
        "\n说明：\n"
        "1. 版本号来自内容哈希，内容相同就是同一个版本；\n"
        "2. parent 形成血缘链，可以追溯每次修改来自哪里；\n"
        "3. evidence / cost 让“为什么接受这次修改”可审计；\n"
        "4. 自进化系统必须能拒绝和回滚，版本化是前提。"
    )


if __name__ == "__main__":
    main()
