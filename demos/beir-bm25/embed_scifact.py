"""为 BEIR SciFact 生成 Dense 向量（批量调用 Ollama /api/embed）。

5,183 篇文档 + 1,109 条查询，单条调用太慢；
这里用 Ollama 原生批量接口，一次编码 32 条。

缓存：
    workspace/scifact_embeddings.npz

运行：
    uv run python embed_scifact.py
"""

import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "workspace" / "scifact"
CACHE_PATH = BASE_DIR / "workspace" / "scifact_embeddings.npz"
EMBED_URL = os.getenv("OLLAMA_EMBED_URL", "http://localhost:11434/api/embed")
EMBED_MODEL = os.getenv("EMBED_MODEL", "qwen3-embedding:0.6b")
BATCH_SIZE = 32
QUERY_INSTRUCTION = (
    "Instruct: Given a scientific claim, retrieve relevant abstracts\nQuery: "
)


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def embedding_fingerprint(corpus: list[dict], queries: list[dict]) -> str:
    payload = EMBED_MODEL + QUERY_INSTRUCTION + "".join(
        item["_id"] + str(len(item.get("text", ""))) for item in corpus
    ) + "".join(item["_id"] for item in queries)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def request_embeddings(texts: list[str]) -> np.ndarray:
    body = json.dumps(
        {"model": EMBED_MODEL, "input": texts}, ensure_ascii=False
    ).encode("utf-8")
    request = urllib.request.Request(
        EMBED_URL,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    # 显式绕过代理：localhost 不应该走 HTTP(S)_PROXY
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=300) as response:
        data = json.loads(response.read().decode("utf-8"))
    vectors = np.asarray(data["embeddings"], dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


def embed_all(texts: list[str], label: str) -> np.ndarray:
    batches = []
    started = time.perf_counter()
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        batches.append(request_embeddings(batch))
        done = min(start + BATCH_SIZE, len(texts))
        if done % 640 == 0 or done == len(texts):
            elapsed = time.perf_counter() - started
            print(f"  {label} {done}/{len(texts)}  已用 {elapsed:.1f}s", flush=True)
    return np.vstack(batches)


def main() -> None:
    if not (DATA_DIR / "corpus.jsonl").exists():
        raise SystemExit("请先运行 prepare_data.py 下载数据")

    corpus = load_jsonl(DATA_DIR / "corpus.jsonl")
    queries = load_jsonl(DATA_DIR / "queries.jsonl")
    fingerprint = embedding_fingerprint(corpus, queries)

    if CACHE_PATH.exists():
        cached = np.load(CACHE_PATH)
        if str(cached["fingerprint"]) == fingerprint:
            print(
                f"加载缓存：{CACHE_PATH.name}  "
                f"docs={cached['doc_vectors'].shape} "
                f"queries={cached['query_vectors'].shape}"
            )
            return
        print("缓存指纹不匹配，重新编码。")

    doc_texts = [
        f"{item.get('title', '')}\n{item.get('text', '')}" for item in corpus
    ]
    query_texts = [
        QUERY_INSTRUCTION + item["text"] for item in queries
    ]
    doc_ids = [item["_id"] for item in corpus]
    query_ids = [item["_id"] for item in queries]

    print(f"编码 {len(doc_texts)} 篇文档（batch={BATCH_SIZE}）...")
    doc_vectors = embed_all(doc_texts, "docs")
    print(f"编码 {len(query_texts)} 条查询（batch={BATCH_SIZE}）...")
    query_vectors = embed_all(query_texts, "queries")

    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        CACHE_PATH,
        fingerprint=np.array(fingerprint),
        doc_ids=np.array(doc_ids),
        doc_vectors=doc_vectors,
        query_ids=np.array(query_ids),
        query_vectors=query_vectors,
    )
    print(
        f"向量已保存：{CACHE_PATH}  "
        f"docs={doc_vectors.shape} queries={query_vectors.shape}"
    )


if __name__ == "__main__":
    main()
