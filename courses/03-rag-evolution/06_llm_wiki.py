"""Lesson 06：LLM Wiki —— 把语料编译成结构化知识页

前面所有 RAG 都是「读时检索」：查询来了才去翻原始分块。
LLM Wiki 换一种思路：预先让模型把语料编译成一组互相链接的 wiki 页面，
查询时只读 wiki。

- 写时成本：每个主题一次生成调用（只做一次，缓存到 index/wiki/）
- 读时收益：页面结构完整、去重、可交叉链接；上下文更紧凑
- 风险：编译可能引入幻觉；页面要标注来源，并定期重建

运行：
    uv run python 06_llm_wiki.py
"""

import os
import re
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

from dense_retrieval import (
    INDEX_DIR,
    QUERY_INSTRUCTION,
    build_or_load_index,
    dense_search,
    embed_texts,
)
from rag_common import BM25, load_chunks, tokenize

load_dotenv()

client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
    api_key=os.getenv("LLM_API_KEY", "ollama"),
)
MODEL = os.getenv("LLM_MODEL", "qwen3:8b")

WIKI_DIR = INDEX_DIR / "wiki"
TOP_K = 3

CONCEPTS = [
    ("rag", "RAG / 检索增强生成", ["RAG", "检索增强"]),
    ("bm25", "BM25 / 关键词检索", ["BM25"]),
    ("embedding", "Embedding / 向量检索", ["Embedding", "向量检索"]),
    ("hybrid-rrf", "混合检索 / RRF", ["混合检索", "RRF"]),
    ("chunking", "分块策略", ["分块"]),
    ("context", "上下文管理", ["上下文"]),
    ("evaluation", "RAG 评测", ["评测", "hit@k"]),
    ("hallucination", "幻觉与引用", ["幻觉"]),
    ("mcp", "MCP / 工具协议", ["MCP"]),
    ("safety", "Agent 安全边界", ["安全", "权限", "沙箱"]),
]

SYSTEM = "你是一个严谨的中文知识库编辑，只依据资料写作。 /no_think"


def llm_text(prompt: str, temperature: float = 0.3) -> str:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
    )
    return (response.choices[0].message.content or "").strip()


def clean_page(content: str) -> str:
    """去掉模型偶尔输出的独立代码围栏行。"""
    lines = [
        line
        for line in content.strip().splitlines()
        if line.strip() not in ("```", "```markdown")
    ]
    return "\n".join(lines).strip()


def build_page(
    slug: str,
    title: str,
    source_chunks: list[dict],
) -> str:
    blocks = []
    for chunk in source_chunks:
        blocks.append(
            f"来源：{chunk['source']}（{chunk['heading']}）\n{chunk['text']}"
        )
    prompt = (
        f"请为主题「{title}」编写一个 Markdown wiki 页面。\n"
        "结构必须包含：\n"
        "## 定义\n"
        "## 关键要点（3-5 条）\n"
        "## 相关概念\n"
        "## 来源（列出原文文件名）\n\n"
        "只依据下面的资料写作，不要编造；资料不足时写「资料未覆盖」。\n\n"
        + "\n\n".join(blocks)
    )
    return f"# {title}\n\n" + llm_text(prompt)


def load_or_build_pages(chunks: list[dict]) -> list[tuple[str, str, str]]:
    WIKI_DIR.mkdir(parents=True, exist_ok=True)
    bm25 = BM25([tokenize(c["text"]) + tokenize(c["heading"]) for c in chunks])

    pages = []
    for index, (slug, title, _) in enumerate(CONCEPTS):
        path = WIKI_DIR / f"{slug}.md"
        if path.exists():
            content = clean_page(path.read_text(encoding="utf-8"))
        else:
            print(f"  生成 wiki 页面 {index + 1}/{len(CONCEPTS)}：{title}")
            query = title.replace(" / ", " ")
            results = bm25.top_k(query, 5)
            source_chunks = [chunks[idx] for _, idx in results]
            content = clean_page(build_page(slug, title, source_chunks))
            path.write_text(content, encoding="utf-8")
        pages.append((slug, title, content))

    return add_cross_links(pages)


def add_cross_links(pages: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    """在页面末尾追加「相关页面」链接（按关键词命中）。"""
    linked = []
    for slug, title, content in pages:
        if "## 相关页面" in content:
            linked.append((slug, title, content))
            continue

        related = []
        for other_slug, other_title, other_keywords in (
            (s, t, k) for s, t, k in CONCEPTS if s != slug
        ):
            if any(keyword in content for keyword in other_keywords):
                related.append(f"- [{other_title}]({other_slug}.md)")

        if related:
            content = content.rstrip() + "\n\n## 相关页面\n" + "\n".join(related) + "\n"
            (WIKI_DIR / f"{slug}.md").write_text(content, encoding="utf-8")
        linked.append((slug, title, content))
    return linked


def wiki_sections(pages: list[tuple[str, str, str]]) -> list[dict]:
    """把 wiki 页面按章节切块，作为可检索单元。"""
    chunks = []
    for slug, title, content in pages:
        parts = re.split(r"(?m)^##\s+", content)
        intro = parts[0].strip()
        if intro:
            chunks.append(
                {"page": title, "heading": "概述", "text": intro}
            )
        for part in parts[1:]:
            heading, _, body = part.partition("\n")
            body = body.strip()
            if body:
                chunks.append(
                    {
                        "page": title,
                        "heading": heading.strip(),
                        "text": f"# {title} > {heading.strip()}\n{body}",
                    }
                )
    return chunks


def main() -> None:
    chunks = load_chunks()
    pages = load_or_build_pages(chunks)
    print(f"\nwiki 已就绪：{len(pages)} 个页面 → {WIKI_DIR}")

    sections = wiki_sections(pages)
    print(f"页面切成 {len(sections)} 个可检索章节，计算向量...")
    wiki_vectors = embed_texts([section["text"] for section in sections])

    question = "混合检索里的 RRF 怎么计算？"

    query_vector = embed_texts([QUERY_INSTRUCTION + question])[0]
    scores = wiki_vectors @ query_vector
    order = np.argsort(-scores)[:TOP_K]
    wiki_results = [(float(scores[i]), int(i)) for i in order]

    raw_vectors = build_or_load_index(chunks)
    raw_results = dense_search(question, raw_vectors, 6)

    wiki_context = "\n\n".join(
        f"[Wiki {rank}] {sections[idx]['page']} > {sections[idx]['heading']}\n"
        f"{sections[idx]['text']}"
        for rank, (_, idx) in enumerate(wiki_results, 1)
    )
    raw_context = "\n\n".join(
        f"[{rank}] {chunks[idx]['source']} > {chunks[idx]['heading']}\n"
        f"{chunks[idx]['text']}"
        for rank, (_, idx) in enumerate(raw_results, 1)
    )

    print("\n" + "=" * 72)
    print("问题：", question)
    print("=" * 72)
    print("\n[wiki 检索命中]")
    for rank, (score, idx) in enumerate(wiki_results, 1):
        section = sections[idx]
        print(
            f"  {rank}. {score:.3f}  {section['page']} > {section['heading']}"
        )

    print("\n[上下文体量对比]")
    print(f"  wiki 上下文：{len(wiki_context)} 字符")
    print(f"  原始分块上下文：{len(raw_context)} 字符")
    if len(wiki_context) <= len(raw_context):
        print("  → 本次 wiki 上下文更紧凑。")
    else:
        print(
            "  → 本次 wiki 上下文没有更短；编译的收益主要在结构与交叉链接，"
            "不一定在字符数，页面质量也有波动。"
        )

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "你是一个严谨的知识库助手，只根据 wiki 页面回答，"
                    "并标注页面与章节。 /no_think"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"wiki 页面：\n\n{wiki_context}\n\n"
                    f"问题：{question}\n\n"
                    "请回答，并标注引用自哪个页面的哪个章节。"
                ),
            },
        ],
    )

    print("\n[基于 wiki 的回答]")
    print(response.choices[0].message.content)

    sample = next(
        (content for _, title, content in pages if "RRF" in title), pages[0][2]
    )
    print("\n" + "=" * 72)
    print("示例页面（节选）")
    print("=" * 72)
    print("\n".join(sample.splitlines()[:18]))
    print(
        "\n说明：wiki 把「读时检索」变成「写时编译」。"
        "页面质量取决于源资料与生成质量；务必保留来源并定期重建。"
    )


if __name__ == "__main__":
    main()
