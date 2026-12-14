"""Lesson 09：代码调用图检索（AST call graph）

符号级代码 RAG 能定位函数，但回答“谁调用了谁 / 最终依赖什么”需要调用关系：
- 用 AST 提取函数/方法定义和调用表达式；
- 建立有向调用边 caller -> callee；
- 支持查询直接调用者、被调用者、多跳下游；
- 对比 Flat BM25 符号上下文 vs 调用图扩展上下文。

局限：AST 静态调用图只做保守解析；动态分发、别名、反射、
跨语言调用需要更复杂的分析（tree-sitter / LSP / SCIP 等）。

运行：
    uv run python 09_code_call_graph.py
"""

import ast
from collections import defaultdict
from pathlib import Path

from domain_utils import CODEBASE_DIR, chat, code_tokens, load_code_symbols, symbol_text
from rag_common import BM25

TOP_K = 3
SYSTEM = "你是代码问答助手，只根据给定的代码符号和调用关系回答。 /no_think"

CASES = [
    {
        "query": "BM25 的 top_k 方法调用了哪个方法？",
        "keywords": ["score"],
    },
    {
        "query": "哪些函数调用了 split_sentences？",
        "keywords": ["chunk_text"],
    },
    {
        "query": "Retriever.search 依赖 BM25 的哪个方法？",
        "keywords": ["top_k"],
    },
    {
        "query": "从 chunk_text 出发沿着调用链能到达哪些函数？",
        "keywords": ["split_sentences"],
    },
    {
        "query": "哪些函数调用了 top_k？",
        "keywords": ["search"],
    },
    {
        "query": "BM25.score 被哪些方法调用？",
        "keywords": ["top_k"],
    },
    {
        "query": "Retriever.search 最终会调用到哪个计分方法？",
        "keywords": ["score"],
    },
]


def iter_functions(tree: ast.AST):
    """产出 (qualified_name, node, class_name_or_None)。"""
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node.name, node, None
        elif isinstance(node, ast.ClassDef):
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    yield f"{node.name}.{child.name}", child, node.name


def build_call_graph() -> tuple[
    dict[str, set[str]], dict[str, set[str]], dict[str, dict]
]:
    """返回 calls、callers、symbols(按图节点名索引)。"""
    definitions: dict[str, tuple[str, ast.AST]] = {}
    raw_calls: dict[str, list[tuple[str, str]]] = defaultdict(list)

    for path in sorted(CODEBASE_DIR.rglob("*.py")):
        if path.name == "__init__.py":
            continue
        module = path.stem
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        local_functions = {name for name, _, _ in iter_functions(tree)}

        for qualified, node, class_name in iter_functions(tree):
            full = f"{module}.{qualified}"
            definitions[full] = (module, node)
            for child in ast.walk(node):
                if not isinstance(child, ast.Call):
                    continue
                func = child.func
                if isinstance(func, ast.Name):
                    raw_calls[full].append(("name", func.id))
                elif isinstance(func, ast.Attribute):
                    raw_calls[full].append(("attr", func.attr))
            # 记录同模块函数，用于名称解析
            raw_calls[full].append(("__module__", module))
            raw_calls[full].append(("__class__", class_name or ""))
            raw_calls[full].append(("__local__", "|".join(sorted(local_functions))))

    # 简化名 -> 全名候选
    by_simple: dict[str, list[str]] = defaultdict(list)
    for full in definitions:
        by_simple[full.split(".")[-1]].append(full)
    by_module_simple: dict[tuple[str, str], str] = {}
    for full in definitions:
        parts = full.split(".")
        module = parts[0]
        simple = parts[-1]
        by_module_simple[(module, simple)] = full

    calls: dict[str, set[str]] = {node: set() for node in definitions}
    for caller, records in raw_calls.items():
        module = next(
            value for kind, value in records if kind == "__module__"
        )
        class_name = next(
            value for kind, value in records if kind == "__class__"
        )
        local_names = set(
            next(value for kind, value in records if kind == "__local__").split("|")
        )
        for kind, target in records:
            if kind.startswith("__"):
                continue
            resolved = None
            if kind == "name":
                resolved = by_module_simple.get((module, target))
                if resolved is None and len(by_simple.get(target, [])) == 1:
                    resolved = by_simple[target][0]
            elif kind == "attr":
                # self.method() 优先解析到当前类
                if class_name:
                    candidate = by_module_simple.get(
                        (module, f"{class_name}.{target}")
                    )
                    if candidate and candidate != caller:
                        resolved = candidate
                if resolved is None:
                    # 其他属性调用：简单名全局唯一时解析
                    candidates = by_simple.get(target, [])
                    if len(candidates) == 1:
                        resolved = candidates[0]
            if resolved and resolved != caller:
                calls[caller].add(resolved)

    callers: dict[str, set[str]] = {node: set() for node in definitions}
    for caller, targets in calls.items():
        for target in targets:
            callers.setdefault(target, set()).add(caller)

    symbols = {}
    for symbol in load_code_symbols():
        module = Path(symbol["source"]).stem
        node = f"{module}.{symbol['symbol']}"
        symbols[node] = symbol
    return calls, callers, symbols


def descendants(calls: dict[str, set[str]], start: str, depth: int = 2) -> set[str]:
    seen = {start}
    frontier = {start}
    for _ in range(depth):
        next_frontier = set()
        for node in frontier:
            for target in calls.get(node, set()):
                if target not in seen:
                    seen.add(target)
                    next_frontier.add(target)
        frontier = next_frontier
        if not frontier:
            break
    return seen - {start}


def flat_context(
    symbols: dict[str, dict], bm25: BM25, order: list[str], query: str, k: int
) -> tuple[str, list[str]]:
    ranked = bm25.top_k(query, len(order))
    selected = [order[index] for _, index in ranked[:k]]
    text = "\n\n".join(
        f"### {node}\n{symbol_text(symbols[node])}" for node in selected
    )
    return text, selected


def graph_context(
    symbols: dict[str, dict],
    calls: dict[str, set[str]],
    callers: dict[str, set[str]],
    bm25: BM25,
    order: list[str],
    query: str,
) -> tuple[str, list[str]]:
    ranked = bm25.top_k(query, len(order))
    seeds = [order[index] for _, index in ranked[:2]]
    included = set(seeds)
    for seed in seeds:
        included |= descendants(calls, seed, depth=2)
        included.update(callers.get(seed, set()))
    edges = []
    for caller in sorted(included):
        for callee in sorted(calls.get(caller, set())):
            if callee in included:
                edges.append(f"{caller} -> {callee}")
    body = "\n\n".join(
        f"### {node}\n{symbol_text(symbols[node])}"
        for node in sorted(included)
        if node in symbols
    )
    context = (
        "调用关系（caller -> callee）：\n"
        + ("\n".join(edges) if edges else "（无）")
        + "\n\n符号代码：\n"
        + body
    )
    return context, sorted(included)


def answer(query: str, context: str) -> str:
    return chat(
        [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": (
                    f"资料：\n{context}\n\n问题：{query}\n"
                    "请只根据资料简洁回答；资料不足以判断时回答“不知道”。"
                ),
            },
        ],
        temperature=0.0,
        max_tokens=140,
    ).strip()


def normalize(text: str) -> str:
    return "".join(text.lower().split())


def coverage(answer_text: str, keywords: list[str]) -> float:
    normalized = normalize(answer_text)
    return sum(
        normalize(keyword) in normalized for keyword in keywords
    ) / len(keywords)


def main() -> None:
    calls, callers, symbols = build_call_graph()
    order = list(symbols)
    bm25 = BM25([code_tokens(symbol_text(symbols[node])) for node in order])

    print("=" * 90)
    print("代码调用图（AST）")
    print("=" * 90)
    print(f"符号数：{len(symbols)}")
    print("调用边：")
    for caller in sorted(calls):
        for callee in sorted(calls[caller]):
            print(f"  {caller} -> {callee}")

    print("\n确定性图查询：")
    for start in (
        "bm25.BM25.top_k",
        "chunking.chunk_text",
        "pipeline.Retriever.search",
    ):
        print(f"  {start}:")
        print(f"    callees = {sorted(calls.get(start, set()))}")
        print(f"    callers = {sorted(callers.get(start, set()))}")
        if start == "pipeline.Retriever.search":
            print(
                "    descendants(depth=2) = "
                f"{sorted(descendants(calls, start, depth=2))}"
            )

    flat_correct = 0
    graph_correct = 0
    flat_chars = []
    graph_chars = []
    for case in CASES:
        query = case["query"]
        flat_ctx, flat_selected = flat_context(
            symbols, bm25, order, query, TOP_K
        )
        graph_ctx, graph_selected = graph_context(
            symbols, calls, callers, bm25, order, query
        )
        flat_answer = answer(query, flat_ctx)
        graph_answer = answer(query, graph_ctx)
        flat_ok = coverage(flat_answer, case["keywords"]) >= 1.0
        graph_ok = coverage(graph_answer, case["keywords"]) >= 1.0
        flat_correct += flat_ok
        graph_correct += graph_ok
        flat_chars.append(len(flat_ctx))
        graph_chars.append(len(graph_ctx))

        print("\n" + "-" * 90)
        print(f"问题：{query}")
        print(
            f"  Flat（{'正确' if flat_ok else '错误'}）选中={flat_selected} "
            f"上下文={len(flat_ctx)}字符"
        )
        print(f"    {flat_answer[:140].replace(chr(10), ' ')}")
        print(
            f"  Graph（{'正确' if graph_ok else '错误'}）扩展={graph_selected} "
            f"上下文={len(graph_ctx)}字符"
        )
        print(f"    {graph_answer[:140].replace(chr(10), ' ')}")

    print("\n" + "=" * 90)
    print("汇总（7 条调用关系问题）")
    print("=" * 90)
    print(f"{'策略':<16} {'正确率':>8} {'平均上下文':>12}")
    print("-" * 40)
    print(
        f"{'Flat BM25':<16} {flat_correct / len(CASES):>7.0%} "
        f"{sum(flat_chars) / len(flat_chars):>12.1f}"
    )
    print(
        f"{'Call graph':<16} {graph_correct / len(CASES):>7.0%} "
        f"{sum(graph_chars) / len(graph_chars):>12.1f}"
    )

    print(
        "\n说明：\n"
        "1. 符号检索能找到函数，但调用关系要额外建图才能可靠查询；\n"
        "2. AST 静态分析是保守的：动态分发、别名、反射、跨语言会漏边；\n"
        "3. 调用图扩展会把 caller/callee 多跳上下文带进来，上下文会变长；\n"
        "4. 小代码库上 Flat BM25 也能靠函数体里的调用文本答对一部分问题；\n"
        "5. 生产可结合 tree-sitter / LSP / SCIP，并支持增量更新与权限过滤。"
    )


if __name__ == "__main__":
    main()
