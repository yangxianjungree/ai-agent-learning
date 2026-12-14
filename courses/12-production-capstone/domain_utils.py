"""Course 11 共用：代码符号、表格、图像文本、LLM 工具。"""

import ast
import csv
import json
import os
import re
import sqlite3
import xml.etree.ElementTree as ET
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from rag_common import tokenize

BASE_DIR = Path(__file__).resolve().parent
CODEBASE_DIR = BASE_DIR / "codebase"
DATA_DIR = BASE_DIR / "data"

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("LLM_API_KEY", "ollama"),
)
MODEL = os.getenv("LLM_MODEL", "qwen3:8b")


def chat(
    messages: list[dict],
    temperature: float = 0.2,
    max_tokens: int | None = None,
) -> str:
    kwargs = {}
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=temperature,
        **kwargs,
    )
    return response.choices[0].message.content or ""


def parse_json(text: str):
    match = re.search(r"\{.*\}|\[.*\]", text, re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


# ---------- 代码符号 ----------
def _signature(name: str, node: ast.AST) -> str:
    try:
        arguments = ast.unparse(node.args)
    except Exception:
        arguments = ""
    return f"{name}({arguments})"


def load_code_symbols() -> list[dict]:
    symbols = []
    for path in sorted(CODEBASE_DIR.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)

        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                for child in node.body:
                    if isinstance(
                        child, (ast.FunctionDef, ast.AsyncFunctionDef)
                    ):
                        name = f"{node.name}.{child.name}"
                        symbols.append(
                            {
                                "source": str(path.relative_to(BASE_DIR)),
                                "symbol": name,
                                "kind": "method",
                                "lineno": child.lineno,
                                "signature": _signature(name, child),
                                "text": ast.get_source_segment(source, child)
                                or "",
                            }
                        )
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                symbols.append(
                    {
                        "source": str(path.relative_to(BASE_DIR)),
                        "symbol": node.name,
                        "kind": "function",
                        "lineno": node.lineno,
                        "signature": _signature(node.name, node),
                        "text": ast.get_source_segment(source, node) or "",
                    }
                )
    return symbols


def code_tokens(text: str) -> list[str]:
    """英文按标识符和 snake_case 片段，中文按 bigram。"""
    tokens = tokenize(text)
    for identifier in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text):
        tokens.extend(
            part.lower() for part in identifier.split("_") if part
        )
    return tokens


def symbol_text(symbol: dict) -> str:
    return f"{symbol['symbol']} {symbol['signature']}\n{symbol['text']}"


# ---------- 表格 ----------
def load_table_rows() -> list[dict]:
    with open(DATA_DIR / "metrics.csv", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def table_schema() -> str:
    return (
        "表 metrics(method TEXT, hit_at_1 REAL, hit_at_4 REAL, "
        "MRR REAL, latency_ms REAL)"
    )


def build_sqlite() -> sqlite3.Connection:
    connection = sqlite3.connect(":memory:")
    connection.execute(
        "CREATE TABLE metrics("
        "method TEXT, hit_at_1 REAL, hit_at_4 REAL, "
        "MRR REAL, latency_ms REAL)"
    )
    rows = load_table_rows()
    connection.executemany(
        "INSERT INTO metrics VALUES (?, ?, ?, ?, ?)",
        [
            (
                row["method"],
                float(row["hit_at_1"]),
                float(row["hit_at_4"]),
                float(row["MRR"]),
                float(row["latency_ms"]),
            )
            for row in rows
        ],
    )
    connection.commit()
    connection.execute("PRAGMA query_only = ON")
    return connection


FORBIDDEN_SQL = (
    "insert",
    "update",
    "delete",
    "drop",
    "alter",
    "attach",
    "detach",
    "pragma",
    "create",
    "replace",
)


def validate_select(sql: str) -> str:
    cleaned = sql.strip().rstrip(";").strip()
    lower = cleaned.lower()
    if not lower.startswith("select"):
        raise ValueError("只允许 SELECT")
    if ";" in cleaned:
        raise ValueError("只允许单条语句")
    if any(keyword in lower for keyword in FORBIDDEN_SQL):
        raise ValueError("包含禁止的 SQL 关键字")
    if "limit" not in lower:
        cleaned += " LIMIT 20"
    return cleaned


def run_select(connection: sqlite3.Connection, sql: str) -> tuple[list[str], list[tuple]]:
    safe_sql = validate_select(sql)
    cursor = connection.execute(safe_sql)
    columns = [description[0] for description in cursor.description]
    rows = [tuple(row) for row in cursor.fetchall()]
    return columns, rows


# ---------- 图像文本 ----------
def load_image_records() -> list[dict]:
    records = json.loads((DATA_DIR / "images.json").read_text(encoding="utf-8"))
    for record in records:
        path = BASE_DIR / record["path"]
        tree = ET.parse(path)
        texts = [
            (element.text or "").strip()
            for element in tree.iter()
            if element.tag.endswith("text") and (element.text or "").strip()
        ]
        record["ocr_text"] = " ".join(texts)
    return records
