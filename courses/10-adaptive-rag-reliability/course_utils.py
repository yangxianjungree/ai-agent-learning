"""Course 10 共用：LLM 调用、JSON 解析、RRF 混合检索、上下文格式化。"""

import json
import os
import re

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

from dense_retrieval import QUERY_INSTRUCTION, embed_texts
from rag_common import BM25, tokenize

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("LLM_API_KEY", "ollama"),
)
MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
RRF_K = 60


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


def rrf_fuse(
    rankings: list[list[tuple[float, int]]],
    weights: tuple[float, ...] = (2.0, 1.0),
    limit: int | None = None,
) -> list[tuple[float, int]]:
    scores: dict[int, float] = {}
    for ranked, weight in zip(rankings, weights):
        for rank, (_, index) in enumerate(ranked, 1):
            scores[index] = scores.get(index, 0.0) + weight / (RRF_K + rank)
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    if limit is not None:
        ordered = ordered[:limit]
    return [(score, index) for index, score in ordered]


def build_hybrid_search(chunks: list[dict], vectors: np.ndarray):
    bm25 = BM25(
        [tokenize(chunk["text"]) + tokenize(chunk["heading"]) for chunk in chunks]
    )

    def search(query: str, k: int = 6) -> list[int]:
        query_vector = embed_texts([QUERY_INSTRUCTION + query])[0]
        dense_scores = vectors @ query_vector
        dense_order = np.argsort(-dense_scores)[: k * 2]
        dense_ranked = [
            (float(dense_scores[index]), int(index)) for index in dense_order
        ]
        bm25_ranked = bm25.top_k(query, k * 2)
        fused = rrf_fuse([bm25_ranked, dense_ranked], limit=k)
        return [index for _, index in fused]

    return search


def format_context(
    chunks: list[dict], indices: list[int], max_chars: int = 8000
) -> str:
    parts = []
    for rank, index in enumerate(indices, 1):
        chunk = chunks[index]
        parts.append(
            f"[{rank}] 来源：{chunk['source']}（{chunk['heading']}）\n"
            f"{chunk['text']}"
        )
    return "\n\n".join(parts)[:max_chars]


def source_coverage(
    indices: list[int], chunks: list[dict], expected: set[str], k: int | None = None
) -> float:
    selected = indices[:k] if k is not None else indices
    got = {chunks[index]["source"] for index in selected}
    return len(got & expected) / len(expected) if expected else 0.0
