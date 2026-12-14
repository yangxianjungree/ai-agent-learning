"""Lesson 02：表格 RAG —— 文本检索 vs 结构化查询

表格问题有两类：
- 查找：Hybrid 的 hit@4 是多少？
- 聚合/过滤：MRR 大于 0.80 的方法有哪些？延迟低于 3ms 且 hit@4=1.0 的有哪些？

本课比较：
1. Naive text RAG：把表格行当文本，BM25 取 top-3 行，让模型回答
2. SQL RAG：让模型生成 SELECT，在只读 SQLite 上执行，再根据结果回答

指标：答案是否正确；同时检查 SQL 的安全校验。

运行：
    uv run python 02_table_rag.py
"""

import sqlite3

from domain_utils import (
    build_sqlite,
    chat,
    load_table_rows,
    parse_json,
    run_select,
    table_schema,
)
from rag_common import BM25, tokenize

TOP_K = 3

CASES = [
    {
        "question": "哪个方法的 MRR 最高？",
        "keywords": ["Hybrid+rerank"],
    },
    {
        "question": "Hybrid 的 hit@4 是多少？",
        "keywords": ["0.938"],
    },
    {
        "question": "MRR 大于 0.80 的方法有哪些？",
        "keywords": [
            "BM25+RM3",
            "Dense+rerank",
            "Hybrid+rerank",
            "SAG2-lite",
            "Contextual",
        ],
    },
    {
        "question": "延迟低于 3ms 且 hit@4 等于 1.0 的方法有哪些？",
        "keywords": ["Contextual"],
    },
    {
        "question": "BM25 和 Hybrid+rerank 的延迟相差多少毫秒？",
        "keywords": ["19.2"],
    },
    {
        "question": "MRR 最高的方法比 BM25 高多少？",
        "keywords": ["0.094"],
    },
]


def row_text(row: dict) -> str:
    return (
        f"{row['method']} | hit@1 {row['hit_at_1']} | "
        f"hit@4 {row['hit_at_4']} | MRR {row['MRR']} | "
        f"latency {row['latency_ms']} ms"
    )


def normalize(text: str) -> str:
    return text.replace(" ", "").lower()


def keyword_hit(answer: str, keywords: list[str]) -> float:
    normalized = normalize(answer)
    matched = sum(normalize(keyword) in normalized for keyword in keywords)
    return matched / len(keywords)


def naive_answer(question: str, rows: list[dict]) -> tuple[str, list[dict]]:
    bm25 = BM25([tokenize(row_text(row)) for row in rows])
    ranked = bm25.top_k(question, TOP_K)
    selected = [rows[index] for _, index in ranked]
    context = "\n".join(row_text(row) for row in selected)
    answer = chat(
        [
            {
                "role": "system",
                "content": "你是表格问答助手，只根据给出的表格行回答。 /no_think",
            },
            {
                "role": "user",
                "content": (
                    f"表格行：\n{context}\n\n问题：{question}\n"
                    "如果这些行不足以回答，请明确说资料不足。"
                ),
            },
        ],
        temperature=0.0,
        max_tokens=250,
    )
    return answer, selected


def generate_sql(question: str) -> tuple[str | None, str]:
    prompt = (
        f"表结构：{table_schema()}\n\n"
        f"问题：{question}\n\n"
        "请写一条 SQLite SELECT 查询来回答问题。"
        "只允许 SELECT，不要 INSERT/UPDATE/DELETE/PRAGMA，"
        "不要多条语句。"
        '只输出 JSON：{"sql":"SELECT ..."}'
    )
    text = chat(
        [
            {"role": "system", "content": "你是 SQL 生成器，只输出 JSON。 /no_think"},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        max_tokens=220,
    )
    data = parse_json(text)
    if isinstance(data, dict) and isinstance(data.get("sql"), str):
        return data["sql"], text
    return None, text


def sql_answer(
    connection: sqlite3.Connection, question: str
) -> tuple[str, str | None, list[str], list[tuple], str]:
    sql, raw = generate_sql(question)
    if not sql:
        return "SQL 生成失败。", None, [], [], raw

    try:
        columns, rows = run_select(connection, sql)
    except Exception as error:
        return f"SQL 执行失败：{error}", sql, [], [], raw

    result_text = "\n".join(
        " | ".join(str(value) for value in row) for row in rows
    )
    answer = chat(
        [
            {
                "role": "system",
                "content": "你是表格问答助手，只根据 SQL 查询结果回答。 /no_think",
            },
            {
                "role": "user",
                "content": (
                    f"问题：{question}\n"
                    f"SQL：{sql}\n"
                    f"列：{columns}\n"
                    f"查询结果：\n{result_text}\n\n"
                    "请用一句中文回答，保留方法名和数值；"
                    "涉及差值时用“相差 X”表述，不要判断谁高谁低。"
                ),
            },
        ],
        temperature=0.0,
        max_tokens=250,
    )
    return answer, sql, columns, rows, raw


def main() -> None:
    rows = load_table_rows()
    print(f"表格行数：{len(rows)}")
    print(f"表结构：{table_schema()}")

    connection = build_sqlite()
    connection.row_factory = sqlite3.Row

    naive_correct = 0
    sql_correct = 0
    results = []

    for case in CASES:
        question = case["question"]

        naive, selected = naive_answer(question, rows)
        naive_coverage = keyword_hit(naive, case["keywords"])

        sql_result, sql, columns, sql_rows, raw = sql_answer(
            connection, question
        )
        sql_coverage = keyword_hit(sql_result, case["keywords"])

        naive_ok = naive_coverage >= 1.0
        sql_ok = sql_coverage >= 1.0
        naive_correct += naive_ok
        sql_correct += sql_ok

        results.append(
            {
                "question": question,
                "naive": naive,
                "naive_ok": naive_ok,
                "selected": selected,
                "sql": sql,
                "sql_rows": sql_rows,
                "sql_answer": sql_result,
                "sql_ok": sql_ok,
            }
        )

        print("\n" + "=" * 86)
        print("问题：", question)
        print("=" * 86)
        print("Naive 检索行：")
        for row in selected:
            print(f"  - {row_text(row)}")
        print(f"Naive 答案（{'正确' if naive_ok else '错误'}）：{naive[:220]}")

        print(f"\nSQL：{sql}")
        print(f"SQL 结果：{sql_rows}")
        print(
            f"SQL 答案（{'正确' if sql_ok else '错误'}）：{sql_result[:220]}"
        )
        if not sql:
            print(f"  原始输出：{raw[:120]}")

    print("\n" + "=" * 86)
    print("汇总")
    print("=" * 86)
    print(f"{'策略':<18} {'正确率':>8}")
    print("-" * 28)
    print(f"{'Naive text RAG':<18} {naive_correct / len(CASES):>7.0%}")
    print(f"{'SQL RAG':<18} {sql_correct / len(CASES):>7.0%}")

    print(
        "\n说明：\n"
        "1. 表格问题不要只做文本 top-k；聚合、过滤、差值需要结构化查询；\n"
        "2. 文本 RAG 只看到 top-3 行，容易漏掉不相关行里的答案；\n"
        "3. SQL 生成必须做 SELECT-only 校验、只读连接、行数上限；\n"
        "4. SQL 生成也可能错，生产要加 schema 约束、执行失败重试和人工兜底；\n"
        "5. 多表/宽表场景还需要 schema 检索、列名消歧和权限控制。"
    )


if __name__ == "__main__":
    main()
