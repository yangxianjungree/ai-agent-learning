"""Lesson 03b：严格本体 —— domain/range、is_a 推理、逆关系与一致性

03_ontology_rag.py 只检查了：
- 实体类型在允许列表里
- 关系名在允许列表里

本课在此基础上加四层约束：

1. domain / range：关系两端必须是规定类型
   例如 solves 只能连接「方法/工具/系统 -> 风险/概念」
2. is_a 推理：A is_a B 且 B 是类标签 → A 获得 B 类型
3. 逆关系：solved_by / mitigated_by 等自动生成
4. 一致性：同一实体多个类型、互斥类冲突

所有计算都基于 03 生成的三元组，不额外调用模型，结果可重复。

运行前先执行：
    uv run python 03_ontology_rag.py
再运行：
    uv run python 03b_ontology_strict.py
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ONTOLOGY_PATH = BASE_DIR / "index" / "ontology_triples.json"

CLASSES = {"概念", "方法", "工具", "指标", "风险", "系统"}

RELATIONS = {
    "is_a",
    "used_for",
    "part_of",
    "solves",
    "contrasts_with",
    "depends_on",
    "mitigates",
}

# 关系两端的类型约束：domain 约束 subject，range 约束 object。
# None 表示不限制。
RELATION_SCHEMA = {
    "solves": ({"方法", "工具", "系统"}, {"风险", "概念"}),
    "mitigates": ({"方法", "工具", "系统"}, {"风险"}),
    "used_for": (
        {"方法", "工具", "系统", "概念"},
        {"概念", "指标", "方法", "风险"},
    ),
    "part_of": (None, None),
    "is_a": (None, None),
    "contrasts_with": (None, None),
    "depends_on": (None, None),
}

INVERSE = {
    "solves": "solved_by",
    "mitigates": "mitigated_by",
    "used_for": "used_by",
    "depends_on": "depended_on_by",
    "part_of": "has_part",
    "contrasts_with": "contrasts_with",
    "is_a": "has_subclass",
}

# 我们认为不能同时成立的类型对（可按领域调整）
DISJOINT_PAIRS = [
    {"方法", "风险"},
    {"工具", "风险"},
    {"指标", "风险"},
    {"系统", "风险"},
]


def load_triples() -> tuple[list[dict], dict]:
    if not ONTOLOGY_PATH.exists():
        raise SystemExit(
            f"缺少 {ONTOLOGY_PATH}，请先运行：uv run python 03_ontology_rag.py"
        )
    payload = json.loads(ONTOLOGY_PATH.read_text(encoding="utf-8"))
    return payload["triples"], payload["stats"]


def basic_ok(triple: dict) -> bool:
    subject = triple["subject"]
    obj = triple["object"]
    return (
        subject["name"]
        and obj["name"]
        and subject["name"] != obj["name"]
        and subject["type"] in CLASSES
        and obj["type"] in CLASSES
        and triple["relation"] in RELATIONS
    )


def schema_violation(
    subject_types: set[str], object_types: set[str], relation: str
) -> str | None:
    domain, range_ = RELATION_SCHEMA.get(relation, (None, None))
    if domain is not None and not (subject_types & domain):
        return "domain"
    if range_ is not None and not (object_types & range_):
        return "range"
    return None


def build_inferred_types(triples: list[dict]) -> tuple[dict[str, set[str]], dict]:
    """从 is_a 边做传递闭包；如果目标名是类标签，则推断源实体的类型。"""
    edges: dict[str, set[str]] = defaultdict(set)
    for triple in triples:
        if triple["relation"] == "is_a":
            edges[triple["subject"]["name"]].add(triple["object"]["name"])

    changed = True
    while changed:
        changed = False
        for source, targets in list(edges.items()):
            for target in list(targets):
                for implied in edges.get(target, set()):
                    if implied not in targets:
                        targets.add(implied)
                        changed = True

    inferred: dict[str, set[str]] = {}
    for name, targets in edges.items():
        types = {target for target in targets if target in CLASSES}
        if types:
            inferred[name] = types
    return inferred, edges


def check_strict(
    triple: dict, inferred: dict[str, set[str]]
) -> tuple[bool, str | None]:
    if not basic_ok(triple):
        return False, "basic"

    subject_types = {triple["subject"]["type"]} | inferred.get(
        triple["subject"]["name"], set()
    )
    object_types = {triple["object"]["type"]} | inferred.get(
        triple["object"]["name"], set()
    )
    violation = schema_violation(
        subject_types, object_types, triple["relation"]
    )
    return violation is None, violation


def type_counts(triples: list[dict]) -> dict[str, Counter]:
    counts: dict[str, Counter] = defaultdict(Counter)
    for triple in triples:
        for side in ("subject", "object"):
            counts[triple[side]["name"]][triple[side]["type"]] += 1
    return counts


def build_inverse_triples(triples: list[dict]) -> list[dict]:
    inverses = []
    for triple in triples:
        relation = INVERSE.get(triple["relation"])
        if relation is None:
            continue
        inverses.append(
            {
                "subject": dict(triple["object"]),
                "relation": relation,
                "object": dict(triple["subject"]),
                "source": triple["source"],
                "inferred": True,
            }
        )
    return inverses


def methods_relation(
    triples: list[dict],
    inferred: dict[str, set[str]],
    relation: str,
    target_keyword: str = "",
) -> list[tuple[dict, set[str]]]:
    rows = []
    for triple in triples:
        if triple["relation"] != relation:
            continue
        subject_types = {triple["subject"]["type"]} | inferred.get(
            triple["subject"]["name"], set()
        )
        if "方法" not in subject_types:
            continue
        if target_keyword and target_keyword not in triple["object"]["name"]:
            continue
        rows.append((triple, subject_types))
    return rows


def main() -> None:
    triples, basic_stats = load_triples()
    raw = basic_stats["raw"]
    inferred, is_a_edges = build_inferred_types(triples)

    print("=" * 78)
    print("严格本体校验（基于 03_ontology_rag.py 的抽取结果）")
    print("=" * 78)
    print(f"原始三元组：{raw}")
    print(
        f"基础校验通过（03）：{basic_stats['valid']} "
        f"({basic_stats['valid']/raw:.1%})"
    )

    strict_no_infer = [
        triple for triple in triples if check_strict(triple, {})[0]
    ]
    strict_with_infer = [
        triple for triple in triples if check_strict(triple, inferred)[0]
    ]

    print(
        f"严格校验（无推理）：{len(strict_no_infer)}/{raw} "
        f"({len(strict_no_infer)/raw:.1%})"
    )
    print(
        f"严格校验（is_a 推理后）：{len(strict_with_infer)}/{raw} "
        f"({len(strict_with_infer)/raw:.1%})"
    )

    reasons = Counter()
    for triple in triples:
        ok, reason = check_strict(triple, inferred)
        if not ok:
            reasons[reason or "unknown"] += 1
    print("\n严格校验拒绝原因：")
    for reason, count in reasons.most_common():
        print(f"  {reason}: {count}")

    print("\n按关系类型统计（保留数 / 总数）：")
    print(f"  {'关系':<14} {'无推理':>10} {'有推理':>10}")
    for relation in sorted(RELATIONS):
        items = [t for t in triples if t["relation"] == relation]
        if not items:
            continue
        no_infer = sum(check_strict(t, {})[0] for t in items)
        with_infer = sum(check_strict(t, inferred)[0] for t in items)
        print(f"  {relation:<14} {no_infer:>5}/{len(items):<4} {with_infer:>5}/{len(items):<4}")

    print("\n被拒绝的示例：")
    rejected = [
        (t, check_strict(t, inferred)[1])
        for t in triples
        if not check_strict(t, inferred)[0]
    ]
    for triple, reason in rejected[:6]:
        print(
            f"  {triple['subject']['name']} [{triple['subject']['type']}] "
            f"--{triple['relation']}--> "
            f"{triple['object']['name']} [{triple['object']['type']}] "
            f"  ({reason})"
        )

    print("\nis_a 推理得到的类型：")
    for name, types in list(inferred.items())[:8]:
        print(f"  {name} ⇒ {', '.join(sorted(types))}")
    print(
        f"  （共 {len(inferred)} 个实体、{sum(len(v) for v in inferred.values())} 个推断类型）"
    )

    counts = type_counts(triples)
    conflicts = {name: c for name, c in counts.items() if len(c) > 1}
    print(f"\n同一实体有多个类型：{len(conflicts)} 个")
    for name, counter in list(conflicts.items())[:5]:
        print(f"  {name}: {dict(counter)}")

    violations = []
    for name, counter in counts.items():
        types = set(counter)
        for pair in DISJOINT_PAIRS:
            if pair <= types:
                violations.append((name, sorted(pair)))
    print(f"\n互斥类冲突：{len(violations)} 个")
    for name, pair in violations[:5]:
        print(f"  {name}: {' / '.join(pair)}")

    inverses = build_inverse_triples(strict_with_infer)
    print(f"\n逆关系：生成 {len(inverses)} 条")
    if inverses:
        sample = inverses[0]
        print(
            f"  示例：{sample['subject']['name']} "
            f"--{sample['relation']}--> {sample['object']['name']}"
        )

    print("\n" + "=" * 78)
    print("用严格图谱查询：哪些方法解决了幻觉？")
    print("=" * 78)
    rows = methods_relation(strict_with_infer, inferred, "solves", "幻觉")
    if rows:
        for triple, types in rows:
            type_label = " / ".join(sorted(types))
            print(
                f"  {triple['subject']['name']} [{type_label}] "
                f"--solves--> {triple['object']['name']}"
                f" [{triple['object']['type']}]"
            )
    else:
        print("  （没有符合严格约束的答案）")

    print("\n说明：")
    print("1. 严格本体把通过率从 97.5% 降到约 85%，主要因为 LLM 把")
    print("   'RAG'、'工具调用' 这类实体标成了宽泛的「概念」。")
    print("2. is_a 推理能根据 'RAG is_a 方法' 补回类型，救回一部分三元组。")
    print("3. 真实系统还需要人工/规则修正类型，或使用更强的抽取模型。")
    print("4. 约束越强，精度越高，但召回会下降——这是本体的权衡。")


if __name__ == "__main__":
    main()
