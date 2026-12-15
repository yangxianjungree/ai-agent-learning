"""Lesson 12：LLM 生成版 Contextual Retrieval

Lesson 02 的程序化上下文只加“文档标题 + 章节标题”前缀。
Anthropic 的 Contextual Retrieval 会让 LLM 为每个分块生成一段
“它在全文中的上下文说明”，再把说明拼到分块前面做检索。

本课用本地 qwen3:8b：
1. 对 57 个 baseline 分块逐个生成不超过 60 字的上下文说明（缓存）
2. 与 baseline、程序化 contextual 前缀在 16 条 gold 查询上比较
   BM25 / Dense 的 hit@4 与 MRR

代价：57 次 LLM 调用 + 57 个分块重新 embedding；说明缓存保存在 workspace/。

运行：
    uv run python 12_llm_contextual_chunking.py
"""

import hashlib
import importlib.util
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from dense_retrieval import QUERY_INSTRUCTION, client, embed_texts
from rag_common import DATA_DIR, load_chunks, load_eval

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE = BASE_DIR / "workspace" / "lesson12"
CACHE_PATH = WORKSPACE / "llm_contexts.json"

load_dotenv()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")

SYSTEM = "你是检索文档增强助手，只输出一句简短中文说明。 /no_think"


def load_lesson02():
    spec = importlib.util.spec_from_file_location(
        "chunking02", BASE_DIR / "02_advanced_chunking.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_documents() -> tuple[dict[str, str], dict[str, str]]:
    titles: dict[str, str] = {}
    texts: dict[str, str] = {}
    for path in sorted(DATA_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        texts[path.name] = text
        title = next(
            (
                line.lstrip("# ").strip()
                for line in text.splitlines()
                if line.startswith("# ")
            ),
            path.name,
        )
        titles[path.name] = title
    return titles, texts


def cache_key(title: str, chunk_text: str) -> str:
    return hashlib.sha256(
        f"{LLM_MODEL}|{title}|{chunk_text}".encode("utf-8")
    ).hexdigest()[:20]


def generate_context(title: str, doc_text: str, chunk: dict) -> str:
    prompt = (
        f"文档标题：《{title}》\n\n"
        f"文档全文：\n{doc_text[:1800]}\n\n"
        f"待增强分块（章节：{chunk['heading']}）：\n{chunk['text'][:600]}\n\n"
        "请用一句不超过 60 字的中文说明：这个分块在整篇文档中处于什么位置、"
        "主要回答什么问题。不要复述分块全文，不要输出编号或解释。"
    )
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        max_tokens=80,
    )
    text = (response.choices[0].message.content or "").strip()
    return " ".join(text.split())[:120]


def build_llm_contextual_chunks() -> tuple[list[dict], int]:
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    cache: dict[str, str] = {}
    if CACHE_PATH.exists():
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))

    titles, texts = load_documents()
    chunks = load_chunks()
    generated = 0
    llm_chunks = []
    for index, chunk in enumerate(chunks, 1):
        source = chunk["source"]
        title = titles.get(source, source)
        key = cache_key(title, chunk["text"])
        context = cache.get(key)
        if not context:
            context = generate_context(title, texts.get(source, ""), chunk)
            cache[key] = context
            generated += 1
            if generated % 10 == 0 or index == len(chunks):
                print(f"  已生成上下文 {index}/{len(chunks)}")
        cleaned_context = context.rstrip("。. ")
        prefix = f"文档《{title}》，章节《{chunk['heading']}》。{cleaned_context}。"
        llm_chunks.append({**chunk, "text": prefix + "\n" + chunk["text"]})

    CACHE_PATH.write_text(
        json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return llm_chunks, generated


def main() -> None:
    lesson02 = load_lesson02()
    eval_set = load_eval()
    queries = [item["query"] for item in eval_set]
    print(f"编码 {len(queries)} 条查询...")
    query_array = embed_texts([QUERY_INSTRUCTION + query for query in queries])
    query_vectors = {
        query: query_array[index] for index, query in enumerate(queries)
    }

    print("生成/加载 LLM 上下文...")
    llm_chunks, generated = build_llm_contextual_chunks()

    strategies = [
        ("baseline", load_chunks()),
        ("contextual-prog", lesson02.contextual_chunks()),
        ("contextual-llm", llm_chunks),
    ]
    print("\n" + "=" * 96)
    print("Contextual Retrieval 对比（16 条 gold 查询）")
    print("=" * 96)
    print(f"本次新生成 LLM 上下文：{generated} 条（总计 {len(llm_chunks)} 块）")
    print(
        f"{'策略':<18} {'块数':>5} {'平均长度':>8} "
        f"{'BM25 hit@4':>11} {'BM25 MRR':>9} "
        f"{'Dense hit@4':>12} {'Dense MRR':>9}"
    )
    print("-" * 96)

    rows = []
    for name, chunks in strategies:
        metrics = lesson02.evaluate(chunks, query_vectors)
        rows.append((name, metrics))
        _, bm25_h4, bm25_mrr = metrics["bm25"]
        _, dense_h4, dense_mrr = metrics["dense"]
        print(
            f"{name:<18} {metrics['chunks']:>5} {metrics['avg_len']:>8.0f} "
            f"{bm25_h4:>10.1%} {bm25_mrr:>9.3f} "
            f"{dense_h4:>11.1%} {dense_mrr:>9.3f}"
        )

    print("\n样例（LLM 生成的上下文前缀）：")
    for chunk in llm_chunks[:3]:
        first_line = chunk["text"].splitlines()[0]
        print(f"  - {first_line[:100]}")

    baseline = rows[0][1]
    llm_row = rows[2][1]
    print("\nbaseline → contextual-llm：")
    print(
        f"  BM25  hit@4 {baseline['bm25'][1]:.1%} → {llm_row['bm25'][1]:.1%}，"
        f"MRR {baseline['bm25'][2]:.3f} → {llm_row['bm25'][2]:.3f}"
    )
    print(
        f"  Dense hit@4 {baseline['dense'][1]:.1%} → {llm_row['dense'][1]:.1%}，"
        f"MRR {baseline['dense'][2]:.3f} → {llm_row['dense'][2]:.3f}"
    )

    print(
        "\n说明：\n"
        "1. LLM 上下文比程序化标题前缀更具体，但会引入生成噪声与额外延迟；\n"
        "2. 每个分块都要调用 LLM，生产要缓存（按文档/分块哈希）并控制预算；\n"
        "3. 上下文生成后分块文本变化，向量索引需要重建；BM25 词频也会变化；\n"
        "4. 小语料 + 16 条查询波动大，必须和 baseline/程序化前缀同时比较；\n"
        "5. 说明本身可能包含幻觉或复述，应限长、抽检，必要时只加关键词式摘要。"
    )


if __name__ == "__main__":
    main()
