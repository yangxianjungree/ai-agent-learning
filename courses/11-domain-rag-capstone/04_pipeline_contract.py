"""Lesson 04：框架的本质 —— 组件契约与可替换管道

LangChain / LlamaIndex / Haystack 的核心价值不是“帮你写 RAG”，
而是定义了一组可组合的接口：Retriever、Generator、Pipeline、Trace。

本课不引入框架，手写一个最小契约：
- Document：统一文档表示
- Retriever：search(query, k) -> list[Document]
- Generator：answer(query, docs) -> str
- RAGPipeline：把两者串起来，并保留 trace

然后替换 BM25 / Hybrid 两种 Retriever，观察同一管道如何复用。

运行：
    uv run python 04_pipeline_contract.py
"""

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from dense_retrieval import QUERY_INSTRUCTION, build_or_load_index, embed_texts
from domain_utils import chat
from rag_common import BM25, load_chunks, tokenize

TOP_K = 4
RRF_K = 60

QUESTIONS = [
    "混合检索里的 RRF 怎么计算？",
    "给 Agent 文件权限时应该做哪些安全措施？",
]


# ---------- 统一文档与组件契约 ----------
@dataclass
class Document:
    doc_id: str
    text: str
    metadata: dict = field(default_factory=dict)


class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[Document]:
        ...


class Generator(Protocol):
    def answer(self, query: str, documents: list[Document]) -> str:
        ...


@dataclass
class PipelineResult:
    query: str
    documents: list[Document]
    answer: str
    trace: dict


class RAGPipeline:
    def __init__(self, retriever: Retriever, generator: Generator):
        self.retriever = retriever
        self.generator = generator

    def run(self, query: str, k: int = TOP_K) -> PipelineResult:
        documents = self.retriever.search(query, k)
        answer = self.generator.answer(query, documents)
        return PipelineResult(
            query=query,
            documents=documents,
            answer=answer,
            trace={
                "retriever": type(self.retriever).__name__,
                "generator": type(self.generator).__name__,
                "num_docs": len(documents),
                "sources": [doc.metadata["source"] for doc in documents],
            },
        )


# ---------- 文档与检索器实现 ----------
def make_documents() -> list[Document]:
    return [
        Document(
            doc_id=f"c{index:03d}",
            text=chunk["text"],
            metadata={
                "source": chunk["source"],
                "heading": chunk["heading"],
            },
        )
        for index, chunk in enumerate(load_chunks())
    ]


class BM25Retriever:
    def __init__(self, documents: list[Document]):
        self.documents = documents
        self.bm25 = BM25(
            [
                tokenize(doc.text) + tokenize(doc.metadata["heading"])
                for doc in documents
            ]
        )

    def search(self, query: str, k: int) -> list[Document]:
        ranked = self.bm25.top_k(query, k)
        return [self.documents[index] for _, index in ranked]


class HybridRetriever:
    def __init__(self, documents: list[Document], vectors: np.ndarray):
        self.documents = documents
        self.vectors = vectors
        self.bm25 = BM25(
            [
                tokenize(doc.text) + tokenize(doc.metadata["heading"])
                for doc in documents
            ]
        )

    def search(self, query: str, k: int) -> list[Document]:
        query_vector = embed_texts([QUERY_INSTRUCTION + query])[0]
        scores = self.vectors @ query_vector
        dense_order = np.argsort(-scores)[: k * 2]
        dense_ranked = [
            (float(scores[index]), int(index)) for index in dense_order
        ]
        bm25_ranked = self.bm25.top_k(query, k * 2)

        fused: dict[int, float] = {}
        for ranked, weight in [(bm25_ranked, 2.0), (dense_ranked, 1.0)]:
            for rank, (_, index) in enumerate(ranked, 1):
                fused[index] = fused.get(index, 0.0) + weight / (RRF_K + rank)
        ordered = sorted(fused.items(), key=lambda item: item[1], reverse=True)
        return [self.documents[index] for index, _ in ordered[:k]]


# ---------- 生成器 ----------
class LLMGenerator:
    def answer(self, query: str, documents: list[Document]) -> str:
        context = "\n\n".join(
            f"[{rank}] 来源：{doc.metadata['source']}"
            f"（{doc.metadata['heading']}）\n{doc.text}"
            for rank, doc in enumerate(documents, 1)
        )
        return chat(
            [
                {
                    "role": "system",
                    "content": "你是严谨的文档问答助手，只依据资料回答。 /no_think",
                },
                {
                    "role": "user",
                    "content": (
                        f"资料：\n{context}\n\n问题：{query}\n"
                        "请回答并标注引用编号。"
                    ),
                },
            ],
            temperature=0.0,
            max_tokens=350,
        )


class TemplateGenerator:
    """不调用 LLM 的测试替身：用于验证管道契约。"""

    def answer(self, query: str, documents: list[Document]) -> str:
        sources = ", ".join(doc.metadata["source"] for doc in documents)
        return f"[template] {query} -> {sources}"


# ---------- 主流程 ----------
def main() -> None:
    documents = make_documents()
    vectors = build_or_load_index(
        [
            {
                "text": doc.text,
                "source": doc.metadata["source"],
                "heading": doc.metadata["heading"],
            }
            for doc in documents
        ]
    )

    pipelines = {
        "BM25": RAGPipeline(BM25Retriever(documents), LLMGenerator()),
        "Hybrid": RAGPipeline(
            HybridRetriever(documents, vectors), LLMGenerator()
        ),
    }

    print("=" * 86)
    print("同一契约，替换 Retriever")
    print("=" * 86)
    print(f"文档数：{len(documents)}")

    # 先用模板生成器验证契约，不花 LLM 调用
    template = RAGPipeline(BM25Retriever(documents), TemplateGenerator())
    check = template.run(QUESTIONS[0], k=2)
    print(f"\n契约自检：{check.answer}")
    print(f"trace：{check.trace}")

    for question in QUESTIONS:
        print("\n" + "=" * 86)
        print("问题：", question)
        print("=" * 86)
        for name, pipeline in pipelines.items():
            result = pipeline.run(question, TOP_K)
            print(f"\n{name} 检索来源：{result.trace['sources']}")
            print(f"{name} 答案：{result.answer[:260]}")

    print(
        "\n说明：\n"
        "1. 框架的核心是契约：Document / Retriever / Generator / Pipeline / Trace；\n"
        "2. 契约稳定后，可以替换 BM25、Hybrid、GraphRAG，而不改上层调用；\n"
        "3. 契约也会泄漏：metadata 字段、token 预算、异步/流式、重试语义都要设计；\n"
        "4. 先用最小接口把业务跑通，再决定是否引入框架，避免被抽象绑架；\n"
        "5. 框架对比见 06_framework_notes.md。"
    )


if __name__ == "__main__":
    main()
