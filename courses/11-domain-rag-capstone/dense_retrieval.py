"""向量检索公共模块：embedding、索引缓存、余弦相似度检索。

Demo 02 和 Demo 04 共用；向量索引保存在 index/ 下，可随时删除重建。
"""

import hashlib
import os

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

from rag_common import BASE_DIR

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("LLM_API_KEY", "ollama"),
)
EMBED_MODEL = os.getenv("EMBED_MODEL", "qwen3-embedding:0.6b")

INDEX_DIR = BASE_DIR / "index"

# Qwen3-Embedding 是 instruction-aware 模型：
# 文档直接编码，查询前加任务说明，检索效果更好。
QUERY_INSTRUCTION = "Instruct: 根据查询检索能回答该问题的中文资料\nQuery: "


def embed_texts(texts: list[str]) -> np.ndarray:
    """逐条调用 Ollama 的 OpenAI 兼容 embeddings 接口，返回归一化向量。"""
    vectors = []
    for i, text in enumerate(texts, 1):
        response = client.embeddings.create(model=EMBED_MODEL, input=text)
        vectors.append(response.data[0].embedding)
        if len(texts) > 1 and (i % 20 == 0 or i == len(texts)):
            print(f"    已编码 {i}/{len(texts)}")
    array = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    return array / np.clip(norms, 1e-12, None)


def build_or_load_index(chunks: list[dict]) -> np.ndarray:
    """按「模型 + 分块内容」生成指纹，缓存向量到 index/。"""
    INDEX_DIR.mkdir(exist_ok=True)
    fingerprint = hashlib.sha256(
        (EMBED_MODEL + "".join(c["text"] for c in chunks)).encode("utf-8")
    ).hexdigest()[:12]
    path = INDEX_DIR / f"dense_{fingerprint}.npz"

    if path.exists():
        vectors = np.load(path)["vectors"]
        print(f"加载已有向量索引：{path.name}  shape={vectors.shape}")
        return vectors

    print(f"计算 {len(chunks)} 个分块的向量（模型 {EMBED_MODEL}）...")
    vectors = embed_texts([c["text"] for c in chunks])
    np.savez(path, vectors=vectors)
    print(f"索引已保存：{path.name}  shape={vectors.shape}")
    return vectors


def dense_search(
    query: str, vectors: np.ndarray, k: int
) -> list[tuple[float, int]]:
    """余弦相似度检索（向量已归一化，点积即相似度）。"""
    query_vector = embed_texts([QUERY_INSTRUCTION + query])[0]
    scores = vectors @ query_vector
    order = np.argsort(-scores)[:k]
    return [(float(scores[i]), int(i)) for i in order]
