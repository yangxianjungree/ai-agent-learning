"""Lesson 03：Ontology RAG —— 用本体约束抽取与检索

本体（Ontology）先规定「有哪些实体类型、允许哪些关系」，
再让模型在这个 schema 内抽取，带来三个好处：

1. 抽取结果可校验，不合法的类型/关系会被拒绝
2. 图谱更干净，查询可以按关系类型精确过滤
3. 回答可以展示「实体 --关系--> 实体」的结构化证据

本课从 16 篇语料抽取类型化三元组，统计校验通过率，
并回答「RAG 解决了什么问题、哪些方法缓解幻觉」这类关系型问题。

运行：
    uv run python 03_ontology_rag.py
"""

import hashlib
import json
import os
import re
from collections import Counter

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

from dense_retrieval import INDEX_DIR, QUERY_INSTRUCTION, embed_texts
from rag_common import DATA_DIR, load_chunks

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("LLM_API_KEY", "ollama"),
)
MODEL = os.getenv("LLM_MODEL", "qwen3:8b")

ONTOLOGY_PATH = INDEX_DIR / "ontology_triples.json"
SYSTEM = "你是一个严谨的中文信息抽取助手，只输出 JSON。 /no_think"

# ---------- 本体定义 ----------
ENTITY_TYPES = ["概念", "方法", "工具", "指标", "风险", "系统"]
RELATIONS = {
    "is_a": "是一种 / 属于",
    "used_for": "用于",
    "part_of": "是组成部分",
    "solves": "解决",
    "contrasts_with": "对比 / 互补于",
    "depends_on": "依赖",
    "mitigates": "缓解",
}


def llm_text(prompt: str, temperature: float = 0.2) -> str:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
    )
    return (response.choices[0].message.content or "").strip()


def parse_json_array(text: str) -> list:
    match = re.search(r"\[.*\]", text, re.S)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    return data if isinstance(data, list) else []


def clean_name(value) -> str:
    return re.sub(r"\s+", " ", str(value)).strip().strip("\"'")[:60]


# ---------- 按本体抽取 ----------
def extract_for_doc(source: str, text: str) -> tuple[list[dict], dict]:
    prompt = (
        "请按给定本体从文档中抽取关系三元组。\n"
        f"实体类型只能是：{ ' / '.join(ENTITY_TYPES) }\n"
        "关系只能从以下键中选择：\n"
        + "\n".join(f"- {key}（{label}）" for key, label in RELATIONS.items())
        + "\n\n输出 JSON 数组，每个元素格式：\n"
        '{"subject":{"name":"实体","type":"类型"},'
        '"relation":"关系键","object":{"name":"实体","type":"类型"}}\n'
        "最多 10 条；只输出 JSON，不要解释。\n\n"
        f"文档（{source}）：\n{text[:1200]}"
    )

    stats = {"raw": 0, "valid": 0, "rejected": 0}
    for attempt in range(2):
        if attempt == 1:
            prompt += "\n\n提醒：上次输出不是合法 JSON，本次只输出 JSON 数组。"
        data = parse_json_array(llm_text(prompt))
        stats["raw"] = len(data)
        valid: list[dict] = []
        for item in data:
            if not isinstance(item, dict):
                stats["rejected"] += 1
                continue
            subject = item.get("subject") or {}
            obj = item.get("object") or {}
            relation = item.get("relation")
            subject_name = clean_name(subject.get("name", ""))
            object_name = clean_name(obj.get("name", ""))
            subject_type = subject.get("type")
            object_type = obj.get("type")
            if (
                subject_name
                and object_name
                and subject_name != object_name
                and subject_type in ENTITY_TYPES
                and object_type in ENTITY_TYPES
                and relation in RELATIONS
            ):
                valid.append(
                    {
                        "subject": {"name": subject_name, "type": subject_type},
                        "relation": relation,
                        "object": {"name": object_name, "type": object_type},
                        "source": source,
                    }
                )
                stats["valid"] += 1
            else:
                stats["rejected"] += 1
        if valid:
            return valid, stats

    print(f"    ⚠️ 解析失败，跳过：{source}")
    return [], stats


def build_or_load_ontology() -> tuple[list[dict], dict]:
    INDEX_DIR.mkdir(exist_ok=True)
    if ONTOLOGY_PATH.exists():
        payload = json.loads(ONTOLOGY_PATH.read_text(encoding="utf-8"))
        return payload["triples"], payload["stats"]

    documents = {
        path.name: path.read_text(encoding="utf-8")
        for path in sorted(DATA_DIR.glob("*.md"))
    }
    print(f"按本体抽取：{len(documents)} 篇文档（每篇 1 次模型调用）...")
    triples: list[dict] = []
    totals = {"raw": 0, "valid": 0, "rejected": 0}
    for i, (source, text) in enumerate(documents.items(), 1):
        print(f"  {i}/{len(documents)}  {source}")
        doc_triples, stats = extract_for_doc(source, text)
        triples.extend(doc_triples)
        for key in totals:
            totals[key] += stats[key]

    payload = {"triples": triples, "stats": totals}
    ONTOLOGY_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"已保存 {len(triples)} 条类型化三元组 → {ONTOLOGY_PATH.name}")
    return triples, totals


# ---------- 图谱工具 ----------
def node_types(triples: list[dict]) -> dict[str, str]:
    votes: dict[str, Counter] = {}
    for triple in triples:
        for side in ("subject", "object"):
            name = triple[side]["name"]
            votes.setdefault(name, Counter())[triple[side]["type"]] += 1
    return {name: counter.most_common(1)[0][0] for name, counter in votes.items()}


def neighbors(triples: list[dict], entity: str) -> list[tuple[str, str, str]]:
    """返回 (关系, 方向, 另一个实体)。"""
    result = []
    for triple in triples:
        if triple["subject"]["name"] == entity:
            result.append((triple["relation"], "out", triple["object"]["name"]))
        elif triple["object"]["name"] == entity:
            result.append((triple["relation"], "in", triple["subject"]["name"]))
    return result


def load_entity_vectors(names: list[str]) -> np.ndarray:
    fingerprint = hashlib.sha256("|".join(sorted(names)).encode("utf-8")).hexdigest()[:12]
    path = INDEX_DIR / f"ontology_entity_emb_{fingerprint}.npz"
    if path.exists():
        return np.load(path)["vectors"]
    print(f"编码 {len(names)} 个实体名...")
    vectors = embed_texts(names)
    np.savez(path, vectors=vectors)
    return vectors


def entity_link(
    query: str, names: list[str], vectors: np.ndarray, top_n: int = 5
) -> list[tuple[str, float]]:
    query_vector = embed_texts([QUERY_INSTRUCTION + query])[0]
    scores = vectors @ query_vector
    order = np.argsort(-scores)[:top_n]
    return [(names[i], float(scores[i])) for i in order]


# ---------- 回答 ----------
def main() -> None:
    triples, stats = build_or_load_ontology()
    types = node_types(triples)

    print("\n" + "=" * 72)
    print("本体抽取统计")
    print("=" * 72)
    raw = max(stats["raw"], 1)
    print(f"  原始三元组：{stats['raw']}")
    print(f"  通过校验：  {stats['valid']}  ({stats['valid']/raw:.1%})")
    print(f"  被拒绝：    {stats['rejected']}")
    print("\n  实体类型分布：")
    for entity_type, count in Counter(types.values()).most_common():
        print(f"    {entity_type}: {count}")
    print("\n  关系类型分布：")
    for relation, count in Counter(t["relation"] for t in triples).most_common():
        print(f"    {relation}: {count}")

    names = sorted(types)
    vectors = load_entity_vectors(names)

    question = "RAG 解决了什么问题？哪些方法可以缓解幻觉？"
    seeds = entity_link(question, names, vectors)

    print("\n" + "=" * 72)
    print("关系型问题：", question)
    print("=" * 72)
    print("链接到的实体：")
    for entity, similarity in seeds:
        entity_type = types.get(entity, "?")
        print(f"  - {entity} [{entity_type}]  (相似度 {similarity:.3f})")

    print("\n类型化关系证据：")
    relation_lines = []
    for entity, _ in seeds:
        for relation, direction, other in neighbors(triples, entity)[:6]:
            arrow = "->" if direction == "out" else "<-"
            line = f"{entity} -[{relation}]-{arrow} {other}"
            relation_lines.append(line)
            print("  " + line)

    # 用检索到的原文片段补充依据
    chunks = load_chunks()
    from rag_common import BM25, tokenize

    bm25 = BM25([tokenize(c["text"]) + tokenize(c["heading"]) for c in chunks])
    results = bm25.top_k(question, 6)
    context_blocks = []
    for rank, (_, idx) in enumerate(results, 1):
        chunk = chunks[idx]
        context_blocks.append(
            f"[{rank}] 来源：{chunk['source']}（{chunk['heading']}）\n{chunk['text']}"
        )

    prompt = (
        "类型化关系证据（来自本体图谱）：\n"
        + "\n".join(relation_lines[:12])
        + "\n\n原文片段：\n\n"
        + "\n\n".join(context_blocks)
        + f"\n\n问题：{question}\n\n"
        "请依据以上证据回答，并引用片段编号。"
    )
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "你是一个严谨的文档问答助手。"
                    "只根据提供的类型化关系和原文片段回答；"
                    "资料不足时说明缺少什么。 /no_think"
                ),
            },
            {"role": "user", "content": prompt},
        ],
    )

    print("\n回答：")
    print(response.choices[0].message.content)
    print(
        "\n说明：本体把关系限制在有限集合内，能拒绝不合法的抽取；"
        "代价是需要领域专家设计 schema，且 schema 过窄会漏掉重要关系。"
    )


if __name__ == "__main__":
    main()
