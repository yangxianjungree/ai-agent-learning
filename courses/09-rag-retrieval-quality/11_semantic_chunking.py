"""Lesson 11：语义分块（Semantic Chunking）

普通分块按固定长度/标题切，可能在话题还没结束时切断。
语义分块把句子编码成向量，相邻句子相似度低时作为断点：

- 逐篇按 Markdown 标题分节
- 节内按句子切分，编码每个句子（缓存到 index/）
- 相邻句子 cosine < threshold 且当前块达到最小长度时断开
- 超过 max_chars 时强制断开
- 在同一套 16 条 gold 查询上对比 baseline 分块的 BM25 / Dense 指标

说明：本课是“相邻句子相似度断点”的轻量语义分块；
生产还有 Late Chunking（需要 token 级 embedding）、
LLM 语义边界判断等方案，但 Ollama embedding 接口不暴露 token 向量。

运行：
    uv run python 11_semantic_chunking.py
"""

import hashlib
import importlib.util
import re
from pathlib import Path

import numpy as np

from dense_retrieval import EMBED_MODEL, INDEX_DIR, QUERY_INSTRUCTION, embed_texts
from rag_common import DATA_DIR, load_chunks, load_eval, split_sentences

BASE_DIR = Path(__file__).resolve().parent
SIM_THRESHOLD = 0.55
MIN_CHARS = 100
MAX_CHARS = 300


def load_lesson02():
    spec = importlib.util.spec_from_file_location(
        "chunking02", BASE_DIR / "02_advanced_chunking.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def markdown_sections(text: str):
    heading = ""
    buffer: list[str] = []

    def flush():
        body = "\n".join(buffer).strip()
        if body:
            yield heading, body

    for line in text.splitlines():
        match = re.match(r"^(#{1,6})\s+(.*)$", line)
        if match:
            yield from flush()
            buffer = []
            heading = match.group(2).strip()
        else:
            buffer.append(line)
    yield from flush()


def collect_sentences() -> list[str]:
    sentences: list[str] = []
    for path in sorted(DATA_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for _, body in markdown_sections(text):
            for sentence in split_sentences(body):
                sentence = sentence.strip()
                if len(sentence) >= 4:
                    sentences.append(sentence)
    return list(dict.fromkeys(sentences))


def embed_sentences_cached(sentences: list[str]) -> dict[str, np.ndarray]:
    INDEX_DIR.mkdir(exist_ok=True)
    fingerprint = hashlib.sha256(
        (EMBED_MODEL + "".join(sentences)).encode("utf-8")
    ).hexdigest()[:12]
    path = INDEX_DIR / f"semantic_sent_{fingerprint}.npz"
    if path.exists():
        vectors = np.load(path)["vectors"]
        print(f"加载句子向量缓存：{path.name} shape={vectors.shape}")
    else:
        print(f"编码 {len(sentences)} 个句子（模型 {EMBED_MODEL}）...")
        vectors = embed_texts(sentences)
        np.savez(path, vectors=vectors)
        print(f"已保存：{path.name}")
    return {sentence: vectors[i] for i, sentence in enumerate(sentences)}


def build_semantic_chunks(
    sentence_vectors: dict[str, np.ndarray],
    threshold: float = SIM_THRESHOLD,
    min_chars: int = MIN_CHARS,
    max_chars: int = MAX_CHARS,
) -> tuple[list[dict], dict[str, int]]:
    chunks: list[dict] = []
    stats = {"semantic_breaks": 0, "size_breaks": 0, "sections": 0}
    for path in sorted(DATA_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        pairs: list[tuple[str, str]] = []
        for heading, body in markdown_sections(text):
            stats["sections"] += 1
            for sentence in split_sentences(body):
                sentence = sentence.strip()
                if len(sentence) >= 4:
                    pairs.append((heading or "正文", sentence))
        if not pairs:
            continue

        current: list[tuple[str, str]] = [pairs[0]]

        def flush_chunk():
            heading = current[0][0]
            content = "\n".join(sentence for _, sentence in current)
            prefix = f"## {heading}\n" if heading and heading != "正文" else ""
            chunks.append(
                {
                    "source": path.name,
                    "heading": heading,
                    "text": prefix + content,
                }
            )

        for (_, previous), item in zip(pairs, pairs[1:]):
            heading, sentence = item
            similarity = float(
                sentence_vectors[previous] @ sentence_vectors[sentence]
            )
            current_len = sum(len(s) for _, s in current) + len(current) - 1
            semantic_break = similarity < threshold and current_len >= min_chars
            size_break = current_len + 1 + len(sentence) > max_chars
            if semantic_break or size_break:
                flush_chunk()
                if semantic_break:
                    stats["semantic_breaks"] += 1
                else:
                    stats["size_breaks"] += 1
                current = [item]
            else:
                current.append(item)
        flush_chunk()
    return chunks, stats


def main() -> None:
    lesson02 = load_lesson02()
    eval_set = load_eval()
    queries = [item["query"] for item in eval_set]
    print(f"编码 {len(queries)} 条查询...")
    query_array = embed_texts([QUERY_INSTRUCTION + query for query in queries])
    query_vectors = {
        query: query_array[i] for i, query in enumerate(queries)
    }

    sentences = collect_sentences()
    sentence_vectors = embed_sentences_cached(sentences)
    semantic_chunks, stats = build_semantic_chunks(sentence_vectors)
    fixed_chunks, _ = build_semantic_chunks(
        sentence_vectors, threshold=-1.0, min_chars=0, max_chars=MAX_CHARS
    )

    strategies = [
        ("baseline", load_chunks()),
        ("fixed-300", fixed_chunks),
        ("semantic", semantic_chunks),
    ]

    print("=" * 92)
    print("语义分块 vs baseline（16 条 gold 查询）")
    print("=" * 92)
    print(
        f"句子数={len(sentences)}；语义断点={stats['semantic_breaks']}；"
        f"长度断点={stats['size_breaks']}；节数={stats['sections']}"
    )
    print(
        f"参数：threshold={SIM_THRESHOLD} min_chars={MIN_CHARS} "
        f"max_chars={MAX_CHARS}"
    )
    print()
    print(
        f"{'策略':<12} {'块数':>5} {'平均长度':>8} "
        f"{'BM25 hit@4':>11} {'BM25 MRR':>9} "
        f"{'Dense hit@4':>12} {'Dense MRR':>9}"
    )
    print("-" * 92)

    rows = []
    for name, chunks in strategies:
        metrics = lesson02.evaluate(chunks, query_vectors)
        rows.append((name, metrics))
        _, bm25_h4, bm25_mrr = metrics["bm25"]
        _, dense_h4, dense_mrr = metrics["dense"]
        print(
            f"{name:<12} {metrics['chunks']:>5} {metrics['avg_len']:>8.0f} "
            f"{bm25_h4:>10.1%} {bm25_mrr:>9.3f} "
            f"{dense_h4:>11.1%} {dense_mrr:>9.3f}"
        )

    baseline, semantic = rows[0][1], rows[2][1]
    print("\n变化（baseline → semantic）：")
    print(
        f"  BM25  hit@4 {baseline['bm25'][1]:.1%} → {semantic['bm25'][1]:.1%}，"
        f"MRR {baseline['bm25'][2]:.3f} → {semantic['bm25'][2]:.3f}"
    )
    print(
        f"  Dense hit@4 {baseline['dense'][1]:.1%} → {semantic['dense'][1]:.1%}，"
        f"MRR {baseline['dense'][2]:.3f} → {semantic['dense'][2]:.3f}"
    )

    print(
        "\n说明：\n"
        "1. 语义分块用相邻句子相似度找话题边界，避免在句子中间或多主题间硬切；\n"
        "2. fixed-300 是对照组：同样按句子合并到 300 字符，但不看语义相似度；\n"
        "3. 需要编码每个句子，建索引成本和延迟高于固定长度分块；\n"
        "4. 阈值/min/max 参数会影响块数、块长和召回，必须用评测集验证；\n"
        "5. 小语料 + 16 条查询波动大，不能凭单次结果断言语义分块更优；\n"
        "6. Late Chunking 需要 token 级 embedding，本课未用 Ollama 文本接口模拟。"
    )


if __name__ == "__main__":
    main()
