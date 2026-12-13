"""Lesson 05：代码更新 —— AST 符号级增量

代码库更新和文档更新类似，但粒度可以更细：
- 用 AST 把 Python 文件拆成函数/类符号
- 符号 ID：`文件::符号名`
- 内容哈希判断符号是否变化
- 只重算变化符号的向量；删除的符号从索引移除

生产环境通常再加 git diff / commit SHA / 分支信息；
本课不实际 git init（遵守仓库单仓库规则），只演示符号级增量。

运行：
    uv run python 05_code_symbols.py
"""

import ast
import hashlib
import shutil
from pathlib import Path

import numpy as np

from incremental_store import BASE_DIR

CODE_DIR = BASE_DIR / "workspace" / "lesson05" / "code"

INITIAL_MATH = '''"""简单数学工具。"""


def add(a, b):
    return a + b


def subtract(a, b):
    return a - b


def multiply(a, b):
    return a * b
'''

INITIAL_TEXT = '''"""简单文本工具。"""


def normalize(text):
    return text.strip().lower()


def tokenize(text):
    return normalize(text).split()
'''

UPDATED_MATH = '''"""简单数学工具。"""


def add(a, b):
    # 支持浮点数
    return float(a) + float(b)


def subtract(a, b):
    return a - b


def divide(a, b):
    if b == 0:
        raise ValueError("除数不能为 0")
    return a / b
'''


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fake_vector(text: str) -> np.ndarray:
    """演示用确定性向量；真实系统应调用 embedding 模型。"""
    seed = int(sha256(text)[:8], 16)
    vector = np.random.default_rng(seed).random(16)
    return vector / np.linalg.norm(vector)


def extract_symbols() -> dict[str, dict]:
    symbols: dict[str, dict] = {}
    for path in sorted(CODE_DIR.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                continue
            segment = ast.get_source_segment(text, node) or ""
            symbol_id = f"{path.name}::{node.name}"
            symbols[symbol_id] = {
                "symbol_id": symbol_id,
                "kind": type(node).__name__,
                "content_hash": sha256(segment),
                "text": segment,
            }
    return symbols


def build_vectors(
    symbols: dict[str, dict],
    previous: dict[tuple[str, str], np.ndarray] | None = None,
) -> tuple[dict[tuple[str, str], np.ndarray], int, int]:
    previous = previous or {}
    vectors: dict[tuple[str, str], np.ndarray] = {}
    reused = computed = 0
    for symbol_id, symbol in symbols.items():
        key = (symbol_id, symbol["content_hash"])
        if key in previous:
            vectors[key] = previous[key]
            reused += 1
        else:
            vectors[key] = fake_vector(symbol["text"])
            computed += 1
    return vectors, reused, computed


def print_symbols(symbols: dict[str, dict], title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)
    print(f"{'符号 ID':<32} {'类型':<10} {'hash':<12}")
    print("-" * 78)
    for symbol in sorted(symbols.values(), key=lambda item: item["symbol_id"]):
        print(
            f"{symbol['symbol_id']:<32} {symbol['kind']:<10} "
            f"{symbol['content_hash'][:10]}"
        )


def main() -> None:
    if CODE_DIR.exists():
        shutil.rmtree(CODE_DIR)
    CODE_DIR.mkdir(parents=True)
    (CODE_DIR / "math_utils.py").write_text(INITIAL_MATH, encoding="utf-8")
    (CODE_DIR / "text_utils.py").write_text(INITIAL_TEXT, encoding="utf-8")

    previous_symbols = extract_symbols()
    previous_vectors, reused, computed = build_vectors(previous_symbols)
    print_symbols(previous_symbols, "初始符号索引")
    print(f"\n初始构建：复用 {reused}，计算 {computed}")

    # 模拟代码更新：修改 add、新增 divide、删除 multiply
    (CODE_DIR / "math_utils.py").write_text(UPDATED_MATH, encoding="utf-8")

    current_symbols = extract_symbols()
    current_vectors, reused, computed = build_vectors(
        current_symbols, previous_vectors
    )

    previous_ids = set(previous_symbols)
    current_ids = set(current_symbols)
    added = sorted(current_ids - previous_ids)
    deleted = sorted(previous_ids - current_ids)
    modified = sorted(
        symbol_id
        for symbol_id in previous_ids & current_ids
        if previous_symbols[symbol_id]["content_hash"]
        != current_symbols[symbol_id]["content_hash"]
    )
    unchanged = sorted(
        symbol_id
        for symbol_id in previous_ids & current_ids
        if previous_symbols[symbol_id]["content_hash"]
        == current_symbols[symbol_id]["content_hash"]
    )

    print_symbols(current_symbols, "更新后的符号索引")
    print("\n" + "=" * 78)
    print("符号级变更")
    print("=" * 78)
    print(f"  新增：{added}")
    print(f"  修改：{modified}")
    print(f"  删除：{deleted}")
    print(f"  未变：{unchanged}")
    print(
        f"\n增量构建：复用 {reused} 个向量，计算 {computed} 个向量"
        f"（总符号 {len(current_symbols)}）"
    )

    print("\n说明：")
    print("1. 代码按 AST 符号切分，比按固定字数切分更符合语义；")
    print("2. 符号 ID 建议带仓库/分支/commit 元数据，避免跨版本冲突；")
    print("3. 修改函数只重算该函数，删除函数要把旧向量从索引移除；")
    print("4. 真实系统通常用 git diff 或 webhook 触发，而不是全量扫描；")
    print("5. 本课用哈希向量演示复用，不调用 embedding 模型。")


if __name__ == "__main__":
    main()
