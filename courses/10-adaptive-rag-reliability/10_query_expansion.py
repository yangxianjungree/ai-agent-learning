"""Lesson 10：查询扩展 —— step-back 与 RAG-Fusion

对比三种检索策略（16 条 gold 查询）：
1. Single：原问题直接 Hybrid top-6
2. Step-back：LLM 生成一个更通用的背景问题，原问题 + 背景问题 RRF 融合
3. RAG-Fusion：LLM 生成 3 个查询变体，原问题 + 变体 RRF 融合

指标：hit@1 / hit@4 / MRR、平均检索次数、平均 LLM 调用。
扩展结果缓存到 workspace/lesson10/。

运行：
    uv run python 10_query_expansion.py
"""

import json

from course_utils import build_hybrid_search, chat, parse_json, rrf_fuse
from dense_retrieval import build_or_load_index
from rag_common import BASE_DIR, load_chunks, load_eval, match_rank

WORKSPACE = BASE_DIR / "workspace" / "lesson10"
CACHE_PATH = WORKSPACE / "expansions.json"

TOP_K = 6
NUM_VARIANTS = 3

STEP_BACK_SYSTEM = "你是查询抽象器，只输出一个查询。 /no_think"
FUSION_SYSTEM = "你是查询改写器，只输出 JSON 数组。 /no_think"


def clean_text(text: str) -> str:
    text = text.strip().split("\n")[0].strip()
    return text.strip("\"'“”‘’")


def generate_step_back(query: str) -> str:
    prompt = (
        "原问题：\n"
        f"{query}\n\n"
        "请把问题抽象成一个更通用的背景问题（step-back），"
        "用于检索基础概念、原理或背景知识。"
        "只输出问题本身，不要解释。"
    )
    text = chat(
        [
            {"role": "system", "content": STEP_BACK_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
        max_tokens=120,
    )
    return clean_text(text) or query


def generate_variants(query: str) -> list[str]:
    prompt = (
        "请为下面的问题生成 3 个不同角度的检索查询（同义改写、拆分、更换术语），"
        "保留原意，不要编造。只输出 JSON 字符串数组。\n\n"
        f"问题：{query}"
    )
    text = chat(
        [
            {"role": "system", "content": FUSION_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=220,
    )
    data = parse_json(text)
    variants = []
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                item = (
                    item.get("query")
                    or item.get("question")
                    or next(iter(item.values()), "")
                )
            value = clean_text(str(item))
            if value and value not in variants:
                variants.append(value)
    return variants[:NUM_VARIANTS] or [query]


def load_or_build_expansions(queries: list[str]) -> dict[str, dict]:
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    cache: dict[str, dict] = {}
    if CACHE_PATH.exists():
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))

    missing = [query for query in queries if query not in cache]
    if missing:
        print(f"生成 {len(missing)} 条查询的 step-back / 变体...")
        for index, query in enumerate(missing, 1):
            step_back = generate_step_back(query)
            variants = generate_variants(query)
            cache[query] = {"step_back": step_back, "variants": variants}
            print(
                f"  {index}/{len(missing)}  {query[:34]}  "
                f"step_back={step_back[:30]}"
            )
        CACHE_PATH.write_text(
            json.dumps(cache, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    else:
        print(f"加载扩展缓存：{CACHE_PATH.name}")
    return cache


def main() -> None:
    chunks = load_chunks()
    vectors = build_or_load_index(chunks)
    search = build_hybrid_search(chunks, vectors)
    eval_set = load_eval()
    queries = [item["query"] for item in eval_set]
    expansions = load_or_build_expansions(queries)

    ranking_cache: dict[str, list[int]] = {}

    def full_ranking(query: str) -> list[int]:
        if query not in ranking_cache:
            ranking_cache[query] = search(query, len(chunks))
        return ranking_cache[query]

    def as_scored(indices: list[int]) -> list[tuple[float, int]]:
        return [(0.0, index) for index in indices]

    def evaluate(ranking_fn) -> tuple[float, float, float]:
        hit1 = hit4 = 0
        mrr = 0.0
        for item in eval_set:
            indices = ranking_fn(item["query"])
            rank = match_rank(as_scored(indices), chunks, item)
            if rank:
                hit1 += rank == 1
                hit4 += rank <= 4
                mrr += 1.0 / rank
        n = len(eval_set)
        return hit1 / n, hit4 / n, mrr / n

    def single_indices(query: str) -> list[int]:
        return full_ranking(query)[:TOP_K]

    def step_back_indices(query: str) -> list[int]:
        info = expansions[query]
        fused = rrf_fuse(
            [as_scored(full_ranking(query)), as_scored(full_ranking(info["step_back"]))],
            weights=(1.0, 1.0),
            limit=TOP_K,
        )
        return [index for _, index in fused]

    def fusion_indices(query: str) -> list[int]:
        info = expansions[query]
        rankings = [full_ranking(query)] + [
            full_ranking(variant) for variant in info["variants"]
        ]
        weights = (2.0,) + (1.0,) * len(info["variants"])
        fused = rrf_fuse(
            [as_scored(ranking) for ranking in rankings],
            weights=weights,
            limit=TOP_K,
        )
        return [index for _, index in fused]

    strategies = [
        ("Single", single_indices, 1.0, 0.0),
        ("Step-back", step_back_indices, 2.0, 1.0),
        (
            "RAG-Fusion",
            fusion_indices,
            1.0 + NUM_VARIANTS,
            1.0,
        ),
    ]

    print("\n" + "=" * 86)
    print("查询扩展对比（16 条 gold 查询）")
    print("=" * 86)
    print(
        f"{'策略':<14} {'hit@1':>7} {'hit@4':>7} {'MRR':>7} "
        f"{'平均检索次数':>12} {'平均 LLM 调用':>13}"
    )
    print("-" * 68)
    for name, ranking_fn, retrieval_calls, llm_calls in strategies:
        hit1, hit4, mrr = evaluate(ranking_fn)
        print(
            f"{name:<14} {hit1:>6.1%} {hit4:>6.1%} {mrr:>7.3f} "
            f"{retrieval_calls:>12.1f} {llm_calls:>13.1f}"
        )

    print("\n扩展示例：")
    for query in queries[:2]:
        info = expansions[query]
        print(f"\n问题：{query}")
        print(f"  step-back：{info['step_back']}")
        print(f"  variants：{info['variants']}")

    print(
        "\n说明：\n"
        "1. step-back 把具体问题提升到背景概念，适合模糊/概念型查询；\n"
        "2. RAG-Fusion 多路召回 + RRF，提升覆盖但增加检索和 LLM 成本；\n"
        "3. 查询变体可能漂移，需要评测集验证而不是默认开启；\n"
        "4. 本课 16 条样本很小，指标差异要结合具体查询分析；\n"
        "5. 生产可缓存扩展结果，并按查询类型选择性启用。"
    )


if __name__ == "__main__":
    main()
