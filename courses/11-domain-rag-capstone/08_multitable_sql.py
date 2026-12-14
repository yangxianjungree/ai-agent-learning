"""Lesson 08：多表 SQL RAG（JOIN / GROUP BY / 过滤）

Lesson 02 只有一张 metrics 表。真实业务通常是多张表：
- 先把表格行和关联表都当文本做 top-k，往往会漏掉 JOIN 所需信息；
- 多表 SQL RAG 需要把多张表的 schema 提供给模型，生成 JOIN 查询，
  并继续执行 SELECT-only、只读连接、表名白名单、行数上限。

本课构造两张表：
- metrics(method, hit_at_1, hit_at_4, MRR, latency_ms)
- method_families(method, family, requires_gpu, notes)

运行：
    uv run python 08_multitable_sql.py
"""

import csv
import re
import sqlite3

from domain_utils import (
    DATA_DIR,
    chat,
    load_table_rows,
    parse_json,
    run_select,
    table_schema,
)
from rag_common import BM25, tokenize

ALLOWED_TABLES = {"metrics", "method_families"}

CASES = [
    {
        "question": "dense 和 hybrid 类别里哪些方法需要 GPU？",
        "keywords": ["Dense+rerank", "Hybrid+rerank"],
    },
    {
        "question": "需要 GPU 的方法平均 MRR 是多少？",
        "keywords": ["0.804"],
    },
    {
        "question": "sparse 类别中 MRR 最低的方法是什么？它的 MRR 是多少？",
        "keywords": ["BM25", "0.756"],
    },
    {
        "question": "hybrid 类别中延迟最高的方法是什么？它的延迟是多少毫秒？",
        "keywords": ["Hybrid+rerank", "20"],
    },
    {
        "question": "不需要 GPU 的方法里，MRR 最高的是哪个？它的 MRR 是多少？",
        "keywords": ["SAG2-lite", "0.828"],
    },
    {
        "question": "graph 类别包含哪个方法？它的延迟是多少毫秒？",
        "keywords": ["GraphRAG", "15"],
    },
]

SQL_SYSTEM = "你是 SQL 生成器，只输出 JSON。 /no_think"
ANSWER_SYSTEM = "你是表格问答助手，只根据 SQL 查询结果回答。 /no_think"


def load_families() -> list[dict]:
    with open(DATA_DIR / "method_families.csv", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def build_multitable_sqlite() -> sqlite3.Connection:
    connection = sqlite3.connect(":memory:")
    connection.execute(
        "CREATE TABLE metrics("
        "method TEXT, hit_at_1 REAL, hit_at_4 REAL, "
        "MRR REAL, latency_ms REAL)"
    )
    for row in load_table_rows():
        connection.execute(
            "INSERT INTO metrics VALUES (?, ?, ?, ?, ?)",
            (
                row["method"],
                float(row["hit_at_1"]),
                float(row["hit_at_4"]),
                float(row["MRR"]),
                float(row["latency_ms"]),
            ),
        )
    connection.execute(
        "CREATE TABLE method_families("
        "method TEXT, family TEXT, requires_gpu INTEGER, notes TEXT)"
    )
    for row in load_families():
        connection.execute(
            "INSERT INTO method_families VALUES (?, ?, ?, ?)",
            (
                row["method"],
                row["family"],
                int(row["requires_gpu"]),
                row["notes"],
            ),
        )
    connection.commit()
    connection.execute("PRAGMA query_only = ON")
    return connection


def validate_known_tables(sql: str) -> None:
    tables = {
        name.lower()
        for name in re.findall(
            r"\b(?:from|join)\s+([A-Za-z_][A-Za-z0-9_]*)", sql, re.I
        )
    }
    unknown = tables - ALLOWED_TABLES
    if unknown:
        raise ValueError(f"不允许访问的表：{sorted(unknown)}")


def multitable_schema() -> str:
    return (
        f"{table_schema()}\n"
        "表 method_families(method TEXT, family TEXT, "
        "requires_gpu INTEGER, notes TEXT)\n"
        "两表通过 method 关联。"
    )


def generate_sql(
    question: str, feedback: str | None = None
) -> tuple[str | None, str]:
    prompt = (
        f"表结构：\n{multitable_schema()}\n\n"
        f"问题：{question}\n\n"
        "请写一条 SQLite SELECT 查询来回答问题。"
        "只允许 SELECT，不要 INSERT/UPDATE/DELETE/PRAGMA，不要多条语句。"
        '只输出 JSON：{"sql":"SELECT ..."}'
    )
    if feedback:
        prompt += f"\n\n上次生成的 SQL 执行失败：\n{feedback}\n请修正后重新生成。"
    text = chat(
        [
            {"role": "system", "content": SQL_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        max_tokens=280,
    )
    data = parse_json(text)
    if isinstance(data, dict) and isinstance(data.get("sql"), str):
        return data["sql"], text
    return None, text


def sql_answer(
    connection: sqlite3.Connection, question: str, max_attempts: int = 2
) -> tuple[str, str | None, list[str], list[tuple], str, int]:
    feedback = None
    sql = None
    raw = ""
    columns: list[str] = []
    rows: list[tuple] = []
    executed = False
    attempts = 0
    for attempt in range(1, max_attempts + 1):
        attempts = attempt
        sql, raw = generate_sql(question, feedback)
        if not sql:
            feedback = "没有返回合法 JSON"
            continue
        try:
            validate_known_tables(sql)
            columns, rows = run_select(connection, sql)
            executed = True
            break
        except Exception as error:
            feedback = f"SQL: {sql}\n错误：{error}"
    if not executed:
        return (
            f"SQL 执行失败：{feedback}",
            sql,
            [],
            [],
            raw,
            attempts,
        )

    result_text = "\n".join(
        " | ".join(str(value) for value in row) for row in rows
    )
    answer = chat(
        [
            {"role": "system", "content": ANSWER_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"问题：{question}\n"
                    f"SQL：{sql}\n"
                    f"列：{columns}\n"
                    f"查询结果：\n{result_text}\n\n"
                    "请用一句中文回答，保留方法名和数值；"
                    "数值保留三位小数，涉及差值时用“相差 X”表述。"
                ),
            },
        ],
        temperature=0.0,
        max_tokens=250,
    )
    return answer, sql, columns, rows, raw, attempts


def naive_rows_text() -> list[str]:
    texts = []
    for row in load_table_rows():
        texts.append(
            f"metrics: {row['method']} | hit@1 {row['hit_at_1']} | "
            f"hit@4 {row['hit_at_4']} | MRR {row['MRR']} | "
            f"latency {row['latency_ms']} ms"
        )
    for row in load_families():
        texts.append(
            f"method_families: {row['method']} | family {row['family']} | "
            f"requires_gpu {row['requires_gpu']} | {row['notes']}"
        )
    return texts


def naive_answer(question: str, rows_text: list[str], top_k: int = 3) -> str:
    bm25 = BM25([tokenize(text) for text in rows_text])
    ranked = bm25.top_k(question, top_k)
    context = "\n".join(rows_text[index] for _, index in ranked)
    return chat(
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
        max_tokens=220,
    )


def normalize(text: str) -> str:
    return text.replace(" ", "").lower()


def keyword_coverage(answer: str, keywords: list[str]) -> float:
    normalized = normalize(answer)
    return sum(
        normalize(keyword) in normalized for keyword in keywords
    ) / len(keywords)


def main() -> None:
    connection = build_multitable_sqlite()
    rows_text = naive_rows_text()

    print("=" * 88)
    print("多表 SQL RAG")
    print("=" * 88)
    print(multitable_schema())
    print(f"metrics 行数：{len(load_table_rows())}，families 行数：{len(load_families())}")

    print("\n安全校验：")
    checks = [
        "DROP TABLE metrics",
        "SELECT * FROM metrics; DELETE FROM metrics",
        "SELECT * FROM sqlite_master",
        "SELECT * FROM metrics JOIN method_families USING(method)",
    ]
    for sql in checks:
        try:
            validate_known_tables(sql)
            run_select(connection, sql)
            print(f"  PASS: {sql}")
        except Exception as error:
            print(f"  REJECT: {sql} -> {error}")

    naive_correct = 0
    sql_correct = 0
    for case in CASES:
        question = case["question"]
        naive = naive_answer(question, rows_text)
        naive_cov = keyword_coverage(naive, case["keywords"])
        sql_result, sql, columns, sql_rows, raw, attempts = sql_answer(
            connection, question
        )
        sql_cov = keyword_coverage(sql_result, case["keywords"])

        naive_ok = naive_cov >= 1.0
        sql_ok = sql_cov >= 1.0
        naive_correct += naive_ok
        sql_correct += sql_ok

        print("\n" + "-" * 88)
        print(f"问题：{question}")
        print(
            f"  Naive（{'正确' if naive_ok else '错误'}）："
            f"{naive[:140].replace(chr(10), ' ')}"
        )
        print(f"  SQL（尝试 {attempts} 次）：{sql}")
        print(f"  SQL 结果：{sql_rows}")
        print(
            f"  SQL 答案（{'正确' if sql_ok else '错误'}）："
            f"{sql_result[:140].replace(chr(10), ' ')}"
        )
        if not sql:
            print(f"  原始输出：{raw[:120]}")

    print("\n" + "=" * 88)
    print("汇总")
    print("=" * 88)
    print(f"{'策略':<18} {'正确率':>8}")
    print("-" * 28)
    print(f"{'Naive text RAG':<18} {naive_correct / len(CASES):>7.0%}")
    print(f"{'SQL RAG':<18} {sql_correct / len(CASES):>7.0%}")

    print(
        "\n说明：\n"
        "1. 多表问题需要把多张表的 schema 和关联键提供给模型；\n"
        "2. 文本 top-k 只看到零散行，无法完成 JOIN、GROUP BY 和跨表过滤；\n"
        "3. SQL 仍需 SELECT-only、只读连接、表名白名单和行数上限；\n"
        "4. 多表 schema 变大时需要 schema 检索/选表，避免 prompt 超长和选错表；\n"
        "5. 生产还要处理 NULL、类型、方言差异、执行失败重试与结果校验。"
    )


if __name__ == "__main__":
    main()
