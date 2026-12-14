"""Lesson 03：本体演化 —— schema v1 → v2、迁移、重验证

本体也是版本化产物。schema 变严之后：
- 旧数据可能不再合法
- 需要迁移（修类型）或丢弃
- 迁移结果要重新验证，并保留血缘

本课用一个 8 条三元组的小数据集演示：
1. schema v1：只检查类型和关系名 → 8/8 通过
2. schema v2：加 domain/range → 部分被拒
3. 迁移：修复已知类型，丢弃仍不合法的三元组
4. 把 schema/data 的新旧版本写入 ArtifactStore

运行：
    uv run python 03_ontology_evolution.py
"""

from copy import deepcopy
from pathlib import Path

from artifact_store import ArtifactStore, show_record

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE = BASE_DIR / "workspace" / "lesson03"

CLASSES = {"概念", "方法", "工具", "指标", "风险", "系统"}

SCHEMA_V1 = {
    "version": 1,
    "entity_types": sorted(CLASSES),
    "relations": ["is_a", "used_for", "solves", "mitigates"],
    "domain_range": {},
}

SCHEMA_V2 = {
    "version": 2,
    "entity_types": sorted(CLASSES),
    "relations": ["is_a", "used_for", "solves", "mitigates"],
    "domain_range": {
        "solves": {
            "domain": ["方法", "工具", "系统"],
            "range": ["风险", "概念"],
        },
        "mitigates": {
            "domain": ["方法", "工具", "系统"],
            "range": ["风险"],
        },
        "used_for": {
            "domain": ["方法", "工具", "系统", "概念"],
            "range": ["概念", "指标", "方法", "风险"],
        },
    },
}

TRIPLES = [
    ("RAG", "方法", "solves", "幻觉", "风险"),
    ("RAG", "概念", "solves", "索引", "概念"),
    ("工具调用", "工具", "mitigates", "异常", "风险"),
    ("向量检索", "方法", "mitigates", "同义表达问题", "风险"),
    ("微调", "方法", "used_for", "领域适配", "概念"),
    ("指标", "指标", "used_for", "分块策略", "方法"),
    ("幻觉", "风险", "solves", "错误", "概念"),
    ("BM25", "方法", "solves", "精确匹配", "指标"),
]

# 已知的类型修复：宽泛的“概念”可以按领域知识细化为“方法”
TYPE_REPAIRS = {
    ("RAG", "概念"): "方法",
}


def as_triple(row: tuple) -> dict:
    subject_name, subject_type, relation, object_name, object_type = row
    return {
        "subject": {"name": subject_name, "type": subject_type},
        "relation": relation,
        "object": {"name": object_name, "type": object_type},
    }


def validate(triple: dict, schema: dict) -> tuple[bool, str]:
    subject = triple["subject"]
    obj = triple["object"]
    if subject["type"] not in CLASSES or obj["type"] not in CLASSES:
        return False, "type"
    if triple["relation"] not in schema["relations"]:
        return False, "relation"

    rules = schema.get("domain_range", {}).get(triple["relation"])
    if rules:
        if subject["type"] not in rules["domain"]:
            return False, "domain"
        if obj["type"] not in rules["range"]:
            return False, "range"
    return True, "ok"


def validate_all(triples: list[dict], schema: dict) -> list[tuple[dict, bool, str]]:
    return [(triple, *validate(triple, schema)) for triple in triples]


def repair_types(triples: list[dict]) -> list[dict]:
    repaired = []
    for triple in triples:
        item = deepcopy(triple)
        for side in ("subject", "object"):
            key = (item[side]["name"], item[side]["type"])
            if key in TYPE_REPAIRS:
                item[side]["type"] = TYPE_REPAIRS[key]
        repaired.append(item)
    return repaired


def main() -> None:
    store = ArtifactStore(WORKSPACE / "artifacts")
    triples = [as_triple(row) for row in TRIPLES]

    schema_v1 = store.save(
        "ontology-schema",
        SCHEMA_V1,
        evidence={"triples": len(triples)},
    )
    data_v1 = store.save(
        "ontology-data",
        {"triples": triples},
        evidence={"validated_against": SCHEMA_V1["version"]},
    )

    results_v1 = validate_all(triples, SCHEMA_V1)
    print("=" * 78)
    print("schema v1（只检查类型和关系名）")
    print("=" * 78)
    print(
        f"通过 {sum(ok for _, ok, _ in results_v1)}/{len(triples)}，"
        f"schema 版本 {schema_v1['version']}"
    )

    results_v2 = validate_all(triples, SCHEMA_V2)
    passed_v2 = sum(ok for _, ok, _ in results_v2)
    print("\n" + "=" * 78)
    print("schema v2（增加 domain/range）")
    print("=" * 78)
    print(f"通过 {passed_v2}/{len(triples)}")
    print("\n被拒绝：")
    for triple, ok, reason in results_v2:
        if ok:
            continue
        print(
            f"  {triple['subject']['name']} [{triple['subject']['type']}] "
            f"--{triple['relation']}--> "
            f"{triple['object']['name']} [{triple['object']['type']}]"
            f"  ({reason})"
        )

    repaired = repair_types(triples)
    results_repaired = validate_all(repaired, SCHEMA_V2)
    kept = [triple for triple, ok, _ in results_repaired if ok]
    dropped = [triple for triple, ok, _ in results_repaired if not ok]

    print("\n" + "=" * 78)
    print("迁移：先修复已知类型，再丢弃仍不合法的数据")
    print("=" * 78)
    print(f"修复规则：{TYPE_REPAIRS}")
    print(f"迁移后通过 {len(kept)}/{len(triples)}，丢弃 {len(dropped)} 条")
    for triple in dropped:
        print(
            f"  丢弃：{triple['subject']['name']} "
            f"--{triple['relation']}--> {triple['object']['name']}"
        )

    schema_v2 = store.save(
        "ontology-schema",
        SCHEMA_V2,
        parent=schema_v1["version"],
        evidence={
            "before": len(triples),
            "after_validation": passed_v2,
            "after_migration": len(kept),
        },
    )
    data_v2 = store.save(
        "ontology-data",
        {"triples": kept},
        parent=data_v1["version"],
        evidence={
            "validated_against": SCHEMA_V2["version"],
            "kept": len(kept),
            "dropped": len(dropped),
        },
    )

    print("\n" + "=" * 78)
    print("版本与血缘")
    print("=" * 78)
    print("schema lineage：")
    for record in store.lineage(schema_v2["version"]):
        show_record(record)
    print("\ndata lineage：")
    for record in store.lineage(data_v2["version"]):
        show_record(record)

    print(
        "\n说明：\n"
        "1. 本体演化会改变“合法数据”的边界，旧数据必须重验证；\n"
        "2. 迁移策略（修复/丢弃/人工复核）本身要版本化；\n"
        "3. 迁移后的数据带父版本，可回溯到旧 schema；\n"
        "4. 生产环境还应做回归评测，确认新本体没有让查询变差。"
    )


if __name__ == "__main__":
    main()
