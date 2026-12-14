"""Course 02 公共模块：分块、中文 tokenizer、BM25、语料加载。

Demo 01 用它演示完整的 RAG 闭环；后续 demo 复用同一套分块与检索逻辑，
保证所有检索方案在同一语料、同一评测集上对比。
"""

import json
import math
import re
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

CHUNK_SIZE = 400
CHUNK_OVERLAP = 80


# ---------- 分块 ----------
def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[。！？!?；;])|\n+", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_text(
    text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> list[str]:
    """按目标长度切分，相邻块保留尾部 overlap 字符。"""
    sentences = split_sentences(text)
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > size:
            chunks.append(current.strip())
            tail = current[-overlap:].strip() if overlap else ""
            current = f"{tail}\n{sentence}" if tail else sentence
        else:
            current = f"{current}\n{sentence}" if current else sentence

    if current.strip():
        chunks.append(current.strip())
    return chunks


def chunk_document(
    source: str,
    text: str,
    size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """按 Markdown 标题切分章节，再对章节正文做重叠切块。"""
    chunks: list[dict] = []
    heading = ""
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer
        body = "\n".join(buffer).strip()
        buffer = []
        if not body:
            return
        for piece in chunk_text(body, size, overlap):
            prefix = f"## {heading}\n" if heading else ""
            chunks.append(
                {"source": source, "heading": heading, "text": prefix + piece}
            )

    for line in text.splitlines():
        match = re.match(r"^(#{1,6})\s+(.*)$", line)
        if match:
            flush()
            heading = match.group(2).strip()
        else:
            buffer.append(line)
    flush()
    return chunks


# ---------- 中文 tokenizer ----------
def tokenize(text: str) -> list[str]:
    """英文按单词，中文用「双字 bigram」，不依赖分词词典。

    实测单字 token 噪声太大，会把稀有词（如 RRF）的权重压下去，因此只保留 bigram。
    """
    text = text.lower()
    tokens = re.findall(r"[a-z0-9_]+", text)
    for seq in re.findall(r"[一-鿿]+", text):
        tokens.extend(seq[i : i + 2] for i in range(len(seq) - 1))  # 双字
    return tokens


# ---------- BM25 ----------
class BM25:
    def __init__(
        self, docs_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75
    ) -> None:
        self.k1 = k1
        self.b = b
        self.docs_tokens = docs_tokens
        self.n_docs = len(docs_tokens)
        self.avg_len = sum(len(d) for d in docs_tokens) / max(self.n_docs, 1)
        self.term_freqs = [Counter(d) for d in docs_tokens]

        doc_freq: Counter[str] = Counter()
        for tf in self.term_freqs:
            doc_freq.update(tf.keys())
        self.idf = {
            term: math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))
            for term, df in doc_freq.items()
        }

    def score(self, query_tokens: list[str], index: int) -> float:
        tf = self.term_freqs[index]
        doc_len = len(self.docs_tokens[index])
        score = 0.0
        for term in set(query_tokens):
            if term not in tf:
                continue
            freq = tf[term]
            idf = self.idf.get(term, 0.0)
            denom = freq + self.k1 * (1 - self.b + self.b * doc_len / self.avg_len)
            score += idf * (freq * (self.k1 + 1)) / denom
        return score

    def top_k(self, query: str, k: int) -> list[tuple[float, int]]:
        query_tokens = tokenize(query)
        scored = [(self.score(query_tokens, i), i) for i in range(self.n_docs)]
        scored.sort(reverse=True)
        return scored[:k]


# ---------- 语料与评测集加载 ----------
def load_chunks(
    size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> list[dict]:
    chunks: list[dict] = []
    for path in sorted(DATA_DIR.glob("*.md")):
        chunks.extend(
            chunk_document(
                path.name, path.read_text(encoding="utf-8"), size, overlap
            )
        )
    return chunks


def load_eval() -> list[dict]:
    with open(BASE_DIR / "eval_queries.json", encoding="utf-8") as f:
        return json.load(f)


# ---------- 检索评测 ----------
def match_rank(
    ranked: list[tuple[float, int]], chunks: list[dict], item: dict
) -> int | None:
    """返回第一个「来源正确且包含 gold 文本」的排名；没有则返回 None。"""
    gold = item.get("gold", "")
    for rank, (_, idx) in enumerate(ranked, 1):
        chunk = chunks[idx]
        if chunk["source"] != item["source"]:
            continue
        if gold and gold not in chunk["text"]:
            continue
        return rank
    return None


def evaluate_search(
    search_fn, chunks: list[dict], eval_set: list[dict]
) -> tuple[float, float, float]:
    """章节级 hit@1 / hit@4 / MRR。"""
    hit1 = hit4 = 0
    mrr = 0.0
    for item in eval_set:
        ranked = search_fn(item["query"], len(chunks))
        rank = match_rank(ranked, chunks, item)
        if rank:
            hit1 += rank == 1
            hit4 += rank <= 4
            mrr += 1 / rank
    n = len(eval_set)
    return hit1 / n, hit4 / n, mrr / n
