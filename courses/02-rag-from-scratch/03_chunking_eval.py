"""Demo 03：分块策略实验与章节级检索评测

同一个 BM25 检索器，只换分块方式，看检索质量怎么变：
- 分块大小：60 / 100 / 150 / 250 / 400 / 800（重叠取块大小 20%）
- 按标题分块 vs 固定窗口分块

评测集 eval_queries.json 除了「预期来源」，还标注了目标章节里的一句 gold 文本。
检索结果中，第一个「来源正确且包含 gold 文本」的分块，就是命中位置。
这样固定窗口分块也能被公平评测。

运行：
    uv run python 03_chunking_eval.py
"""

from rag_common import (
    DATA_DIR,
    BM25,
    evaluate_search,
    load_chunks,
    load_eval,
    tokenize,
)


def load_fixed_chunks(size: int, overlap: int) -> list[dict]:
    """固定窗口分块：完全忽略标题和段落边界。"""
    chunks: list[dict] = []
    step = max(1, size - overlap)
    for path in sorted(DATA_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for start in range(0, len(text), step):
            piece = text[start : start + size].strip()
            if piece:
                chunks.append(
                    {"source": path.name, "heading": "", "text": piece}
                )
    return chunks


def evaluate_config(chunks: list[dict], eval_set: list[dict]) -> tuple:
    """返回 (平均长度, hit@1, hit@4, MRR)。"""
    index = BM25(
        [tokenize(c["text"]) + tokenize(c["heading"]) for c in chunks]
    )
    avg_len = sum(len(c["text"]) for c in chunks) / len(chunks)
    hit1, hit4, mrr = evaluate_search(
        lambda query, k: index.top_k(query, k), chunks, eval_set
    )
    return avg_len, hit1, hit4, mrr


def main() -> None:
    eval_set = load_eval()
    rows: list[tuple] = []

    for size in [60, 100, 150, 250, 400, 800]:
        overlap = size // 5
        chunks = load_chunks(size=size, overlap=overlap)
        avg_len, hit1, hit4, mrr = evaluate_config(chunks, eval_set)
        rows.append(
            (
                f"标题分块 size={size:<3d} overlap={overlap:<3d}",
                len(chunks),
                avg_len,
                hit1,
                hit4,
                mrr,
            )
        )

    for size in [200, 400, 800]:
        overlap = size // 5
        chunks = load_fixed_chunks(size=size, overlap=overlap)
        avg_len, hit1, hit4, mrr = evaluate_config(chunks, eval_set)
        rows.append(
            (
                f"固定窗口 size={size:<3d} overlap={overlap:<3d}",
                len(chunks),
                avg_len,
                hit1,
                hit4,
                mrr,
            )
        )

    rows.sort(key=lambda row: row[5], reverse=True)

    print("=" * 80)
    print("分块策略对比（章节级评测，按 MRR 排序）")
    print("=" * 80)
    print(
        f"{'策略':<34} {'块数':>5} {'平均长度':>8} "
        f"{'hit@1':>7} {'hit@4':>7} {'MRR':>7}"
    )
    print("-" * 80)
    for name, count, avg_len, hit1, hit4, mrr in rows:
        print(
            f"{name:<34} {count:>5} {avg_len:>8.0f} "
            f"{hit1:>6.1%} {hit4:>6.1%} {mrr:>7.3f}"
        )

    print("\n结论")
    print("-" * 80)
    print(f"本次评测的最佳配置：{rows[0][0]}")
    print(
        "注意：这个结果和直觉相反——本语料章节很短（平均约 90 字），\n"
        "标题分块被限制在章节边界内，块太短，包含的查询词更少；\n"
        "固定窗口 400/80 的块更长，反而在 hit@k 上占优。\n"
        "\n"
        "这说明：\n"
        "1. 「按标题分块更好」不是无条件成立的，必须用评测集验证；\n"
        "2. 标题分块若想利用更大的 size，需要把相邻小节合并到目标长度；\n"
        "3. 固定窗口丢掉了标题和结构，引用与可读性会更差，选型要综合看。\n"
        "换语料时，size 和 overlap 的结论会变化，务必重新评测。"
    )


if __name__ == "__main__":
    main()
