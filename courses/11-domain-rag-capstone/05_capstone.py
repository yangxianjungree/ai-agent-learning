"""Lesson 05：Capstone —— 多源 RAG 助手

把前面几课拼起来：
- 文档：Markdown 语料，Hybrid 检索
- 代码：AST 符号，BM25
- 表格：SQLite + text-to-SQL
- 图像：caption + OCR 文本检索

一个规则路由器按问题类型选择来源，统一回答并给出引用。
评测 8 条混合问题：路由、来源命中、答案关键词。

运行：
    uv run python 05_capstone.py
"""

import numpy as np

from dense_retrieval import QUERY_INSTRUCTION, build_or_load_index, embed_texts
from domain_utils import (
    build_sqlite,
    chat,
    code_tokens,
    load_code_symbols,
    load_image_records,
    load_table_rows,
    parse_json,
    run_select,
    symbol_text,
    table_schema,
)
from rag_common import BM25, load_chunks, tokenize

TOP_K = 6
RRF_K = 60

CASES = [
    {
        "query": "混合检索里的 RRF 怎么计算？",
        "route": "docs",
        "expected": "09-hybrid-search.md",
        "keywords": ["k+rank", "60"],
    },
    {
        "query": "给 Agent 文件权限时应该做哪些安全措施？",
        "route": "docs",
        "expected": "14-safety.md",
        "keywords": ["权限", "沙箱"],
    },
    {
        "query": "rrf_fuse 的 k 参数默认值是多少？",
        "route": "code",
        "expected": "rrf_fuse",
        "keywords": ["60"],
    },
    {
        "query": "chunk_text 的 overlap 默认值是多少？",
        "route": "code",
        "expected": "chunk_text",
        "keywords": ["80"],
    },
    {
        "query": "哪个方法的 MRR 最高？",
        "route": "table",
        "expected": "Hybrid+rerank",
        "keywords": ["Hybrid+rerank"],
    },
    {
        "query": "Hybrid 的 hit@4 是多少？",
        "route": "table",
        "expected": "0.938",
        "keywords": ["0.938"],
    },
    {
        "query": "预算图中 Q4 的数值是多少？",
        "route": "image",
        "expected": "budget_chart",
        "keywords": ["210"],
    },
    {
        "query": "哪张图展示了 RAG 的四个步骤？",
        "route": "image",
        "expected": "rag_flow",
        "keywords": ["rag_flow"],
    },
]


def normalize(text: str) -> str:
    return text.replace(" ", "").lower()


def keyword_hit(answer: str, keywords: list[str]) -> float:
    normalized = normalize(answer)
    return sum(
        normalize(keyword) in normalized for keyword in keywords
    ) / len(keywords)


def route_query(query: str) -> str:
    if any(
        keyword in query
        for keyword in ["函数", "参数", "代码", "默认值", "返回", "symbol"]
    ):
        return "code"
    if any(
        keyword in query
        for keyword in ["图", "预算", "架构", "Q1", "Q2", "Q3", "Q4"]
    ):
        return "image"
    if any(
        keyword in query
        for keyword in ["MRR", "hit@4", "方法", "延迟", "表格", "指标"]
    ):
        return "table"
    return "docs"


# ---------- 文档源 ----------
class DocSource:
    def __init__(self):
        self.chunks = load_chunks()
        self.vectors = build_or_load_index(self.chunks)
        self.bm25 = BM25(
            [
                tokenize(chunk["text"]) + tokenize(chunk["heading"])
                for chunk in self.chunks
            ]
        )
        self.query_vectors: dict[str, np.ndarray] = {}

    def search(self, query: str, k: int = TOP_K) -> list[dict]:
        if query not in self.query_vectors:
            self.query_vectors[query] = embed_texts(
                [QUERY_INSTRUCTION + query]
            )[0]
        scores = self.vectors @ self.query_vectors[query]
        dense_order = np.argsort(-scores)[: k * 2]
        dense_ranked = [
            (float(scores[index]), int(index)) for index in dense_order
        ]
        bm25_ranked = self.bm25.top_k(query, k * 2)

        fused: dict[int, float] = {}
        for ranked, weight in [(bm25_ranked, 2.0), (dense_ranked, 1.0)]:
            for rank, (_, index) in enumerate(ranked, 1):
                fused[index] = fused.get(index, 0.0) + weight / (RRF_K + rank)
        ordered = sorted(fused.items(), key=lambda item: item[1], reverse=True)
        return [self.chunks[index] for index, _ in ordered[:k]]

    def answer(self, query: str, chunks: list[dict]) -> str:
        context = "\n\n".join(
            f"[{rank}] 来源：{chunk['source']}（{chunk['heading']}）\n"
            f"{chunk['text']}"
            for rank, chunk in enumerate(chunks, 1)
        )
        return chat(
            [
                {
                    "role": "system",
                    "content": "你是文档问答助手，只依据资料回答。 /no_think",
                },
                {
                    "role": "user",
                    "content": (
                        f"资料：\n{context}\n\n问题：{query}\n"
                        "请回答并标注引用编号，尽量保留资料中的关键术语原文。"
                    ),
                },
            ],
            temperature=0.0,
            max_tokens=350,
        )


# ---------- 代码源 ----------
class CodeSource:
    def __init__(self):
        self.symbols = load_code_symbols()
        self.bm25 = BM25(
            [code_tokens(symbol_text(symbol)) for symbol in self.symbols]
        )

    def search(self, query: str, k: int = 3) -> list[dict]:
        tokens = code_tokens(query)
        scored = [
            (self.bm25.score(tokens, index), index)
            for index in range(len(self.symbols))
        ]
        scored.sort(reverse=True)
        return [self.symbols[index] for _, index in scored[:k]]

    def answer(self, query: str, symbols: list[dict]) -> str:
        context = "\n\n".join(
            f"[{rank}] {symbol['symbol']} "
            f"({symbol['source']}:{symbol['lineno']})\n{symbol['text']}"
            for rank, symbol in enumerate(symbols, 1)
        )
        return chat(
            [
                {
                    "role": "system",
                    "content": "你是代码问答助手，只根据代码回答。 /no_think",
                },
                {
                    "role": "user",
                    "content": (
                        f"代码：\n{context}\n\n问题：{query}\n"
                        "请给出答案和对应的符号名。"
                    ),
                },
            ],
            temperature=0.0,
            max_tokens=250,
        )


# ---------- 表格源 ----------
class TableSource:
    def __init__(self):
        self.connection = build_sqlite()
        self.rows = load_table_rows()

    def generate_sql(self, question: str) -> str | None:
        prompt = (
            f"表结构：{table_schema()}\n\n问题：{question}\n\n"
            "请写一条 SQLite SELECT 查询。只允许 SELECT，"
            "不要多条语句。只输出 JSON：{\"sql\":\"SELECT ...\"}"
        )
        text = chat(
            [
                {
                    "role": "system",
                    "content": "你是 SQL 生成器，只输出 JSON。 /no_think",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=220,
        )
        data = parse_json(text)
        if isinstance(data, dict) and isinstance(data.get("sql"), str):
            return data["sql"]
        return None

    def answer(self, question: str) -> tuple[str, list[tuple], str | None]:
        sql = self.generate_sql(question)
        if not sql:
            return "SQL 生成失败。", [], None
        try:
            columns, rows = run_select(self.connection, sql)
        except Exception as error:
            return f"SQL 执行失败：{error}", [], sql

        result_text = "\n".join(
            " | ".join(str(value) for value in row) for row in rows
        )
        answer = chat(
            [
                {
                    "role": "system",
                    "content": "你是表格问答助手，只根据查询结果回答。 /no_think",
                },
                {
                    "role": "user",
                    "content": (
                        f"问题：{question}\nSQL：{sql}\n"
                        f"列：{columns}\n结果：\n{result_text}\n"
                        "请用一句中文回答，保留方法名和数值；"
                        "涉及差值时用“相差 X”表述。"
                    ),
                },
            ],
            temperature=0.0,
            max_tokens=200,
        )
        return answer, rows, sql


# ---------- 图像源 ----------
class ImageSource:
    def __init__(self):
        self.records = load_image_records()
        self.bm25 = BM25(
            [
                tokenize(
                    record["caption"]
                    + " "
                    + record["ocr_text"]
                    + " "
                    + record["id"]
                )
                for record in self.records
            ]
        )

    def search(self, query: str) -> dict:
        ranked = self.bm25.top_k(query, 1)
        return self.records[ranked[0][1]]

    def answer(self, query: str, record: dict) -> str:
        return chat(
            [
                {
                    "role": "system",
                    "content": "你是多模态文档问答助手，只根据图像文本回答。 /no_think",
                },
                {
                    "role": "user",
                    "content": (
                        f"图像：{record['id']}\n"
                        f"caption：{record['caption']}\n"
                        f"OCR：{record['ocr_text']}\n\n"
                        f"问题：{query}\n"
                        "请直接回答；问哪张图时给出英文图像 id"
                        "（例如 rag_flow），不要输出序号；数值题保留数字。"
                    ),
                },
            ],
            temperature=0.0,
            max_tokens=200,
        )


def main() -> None:
    docs = DocSource()
    code = CodeSource()
    table = TableSource()
    images = ImageSource()

    rows = []
    route_correct = 0
    source_hits = 0
    answer_hits = 0

    for case in CASES:
        query = case["query"]
        predicted_route = route_query(query)
        route_ok = predicted_route == case["route"]
        route_correct += route_ok

        source_hit = False
        answer = ""
        detail = ""

        if predicted_route == "docs":
            chunks = docs.search(query, TOP_K)
            sources = [chunk["source"] for chunk in chunks]
            source_hit = case["expected"] in sources
            answer = docs.answer(query, chunks)
            detail = f"sources={sources}"
        elif predicted_route == "code":
            symbols = code.search(query, 3)
            names = [symbol["symbol"] for symbol in symbols]
            source_hit = case["expected"] in names
            answer = code.answer(query, symbols)
            detail = f"symbols={names}"
        elif predicted_route == "table":
            answer, sql_rows, sql = table.answer(query)
            source_hit = bool(sql_rows)
            detail = f"sql={sql} rows={sql_rows}"
        else:
            record = images.search(query)
            source_hit = record["id"] == case["expected"]
            answer = images.answer(query, record)
            detail = f"image={record['id']}"

        answer_ok = keyword_hit(answer, case["keywords"]) >= 1.0
        source_hits += source_hit
        answer_hits += answer_ok

        rows.append(
            {
                "query": query,
                "expected_route": case["route"],
                "route": predicted_route,
                "route_ok": route_ok,
                "source_hit": source_hit,
                "answer": answer,
                "answer_ok": answer_ok,
                "detail": detail,
            }
        )

    print("=" * 96)
    print("Capstone：多源 RAG")
    print("=" * 96)
    print(
        f"{'#':<3} {'路由':<8} {'问题':<34} "
        f"{'路由正确':>8} {'来源命中':>8} {'答案正确':>8}"
    )
    print("-" * 78)
    for index, row in enumerate(rows, 1):
        query = row["query"]
        if len(query) > 30:
            query = query[:30] + "…"
        print(
            f"{index:<3} {row['route']:<8} {query:<34} "
            f"{'✓' if row['route_ok'] else '✗':>8} "
            f"{'✓' if row['source_hit'] else '✗':>8} "
            f"{'✓' if row['answer_ok'] else '✗':>8}"
        )

    total = len(rows)
    print("-" * 78)
    print(
        f"路由准确率：{route_correct / total:.0%}  "
        f"来源命中：{source_hits / total:.0%}  "
        f"答案正确：{answer_hits / total:.0%}"
    )

    print("\n明细：")
    for index, row in enumerate(rows, 1):
        print(f"\n{index}. {row['query']}")
        print(f"   期望路由={row['expected_route']} 实际={row['route']}")
        print(f"   {row['detail']}")
        print(f"   答案：{row['answer'][:260]}")

    print(
        "\n说明：\n"
        "1. Capstone 的关键不是堆模型，而是把不同数据源接入统一契约；\n"
        "2. 规则路由在本课标注上足够稳定；生产可用规则优先 + LLM 兜底；\n"
        "3. 每个源都要有自己的检索、答案格式、权限和失败处理；\n"
        "4. 表格走 SQL、代码走符号、图像走 caption/OCR、文档走 Hybrid；\n"
        "5. 真实系统还要加 trace、成本预算、缓存、权限和回归评测。"
    )


if __name__ == "__main__":
    main()
