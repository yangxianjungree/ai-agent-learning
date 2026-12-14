"""同一套 BM25 检索：自写契约 vs LangChain vs LlamaIndex vs Haystack vs DSPy

目的不是比较检索质量（都共用同一个 BM25），而是比较：
- 适配代码量
- 依赖数量
- 调用延迟
- 接口/生态带来的抽象成本

DSPy 的定位更偏“LM 程序范式”（Signature / Module / 优化器）：
这里用自定义 RetrieverModel 接入同一 BM25，并用 DummyLM 离线验证
`Retrieve -> Signature -> Prediction` 的契约，不比较真实 LLM 生成延迟。

运行：
    uv run python compare.py
"""

import importlib.metadata
import inspect
import time
from dataclasses import dataclass
from typing import Any

import dspy
from dspy.utils import DummyLM
from haystack import Document as HaystackDocument
from haystack import component
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from llama_index.core.retrievers import BaseRetriever as LlamaBaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode

from rag_common import BM25, load_chunks, load_eval, tokenize

TOP_K = 4
TIMING_ROUNDS = 200


@dataclass
class Hit:
    source: str
    heading: str
    text: str
    score: float


class CustomBM25Retriever:
    """自写契约：一个类 + 一个 search 方法。"""

    def __init__(self, chunks: list[dict], bm25: BM25):
        self.chunks = chunks
        self.bm25 = bm25

    def search(self, query: str, k: int = TOP_K) -> list[Hit]:
        ranked = self.bm25.top_k(query, len(self.chunks))
        return [
            Hit(
                source=self.chunks[index]["source"],
                heading=self.chunks[index]["heading"],
                text=self.chunks[index]["text"],
                score=score,
            )
            for score, index in ranked[:k]
        ]


class LangChainBM25Retriever(BaseRetriever):
    """LangChain 适配：实现 _get_relevant_documents。"""

    documents: list[Document]
    bm25: Any

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        ranked = self.bm25.top_k(query, len(self.documents))
        return [self.documents[index] for _, index in ranked[:TOP_K]]


class LlamaIndexBM25Retriever(LlamaBaseRetriever):
    """LlamaIndex 适配：实现 _retrieve。"""

    def __init__(self, nodes: list[TextNode], bm25: BM25):
        super().__init__()
        self.nodes = nodes
        self.bm25 = bm25

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        ranked = self.bm25.top_k(
            query_bundle.query_str, len(self.nodes)
        )
        return [
            NodeWithScore(node=self.nodes[index], score=score)
            for score, index in ranked[:TOP_K]
        ]


@component
class HaystackBM25Retriever:
    """Haystack 适配：@component + run() 返回 documents。"""

    def __init__(self, documents: list[HaystackDocument], bm25: BM25):
        self.documents = documents
        self.bm25 = bm25

    @component.output_types(documents=list[HaystackDocument])
    def run(self, query: str, top_k: int = TOP_K) -> dict:
        ranked = self.bm25.top_k(query, len(self.documents))
        return {
            "documents": [self.documents[index] for _, index in ranked[:top_k]]
        }


@dataclass
class DspyPassage:
    long_text: str
    source: str


class Bm25RM:
    """DSPy RetrieverModel：返回带 long_text 的 passage 对象。"""

    def __init__(self, chunks: list[dict], bm25: BM25):
        self.chunks = chunks
        self.bm25 = bm25

    def __call__(self, query: str, k: int = TOP_K, **kwargs):
        ranked = self.bm25.top_k(query, len(self.chunks))
        return [
            DspyPassage(self.chunks[index]["text"], self.chunks[index]["source"])
            for _, index in ranked[:k]
        ]


class RAGSignature(dspy.Signature):
    """根据检索到的资料回答问题。"""

    question: str = dspy.InputField()
    context: list[str] = dspy.InputField()
    answer: str = dspy.OutputField()


class RAGModule(dspy.Module):
    """DSPy 程序：Retrieve 参数 + Predict 生成。"""

    def __init__(self, k: int = TOP_K):
        super().__init__()
        self.retrieve = dspy.Retrieve(k=k)
        self.generate = dspy.Predict(RAGSignature)

    def forward(self, question: str):
        passages = self.retrieve(question).passages
        return self.generate(question=question, context=passages)


def source_of(item: Any, kind: str, text_to_source: dict[str, str]) -> str:
    if kind == "custom":
        return item.source
    if kind == "langchain":
        return item.metadata["source"]
    if kind == "haystack":
        return item.meta["source"]
    if kind == "dspy":
        return text_to_source[item]
    return item.node.metadata["source"]


def build_retrievers(chunks: list[dict], bm25: BM25):
    custom = CustomBM25Retriever(chunks, bm25)

    langchain = LangChainBM25Retriever(
        documents=[
            Document(
                page_content=chunk["text"],
                metadata={
                    "source": chunk["source"],
                    "heading": chunk["heading"],
                },
            )
            for chunk in chunks
        ],
        bm25=bm25,
    )

    llama = LlamaIndexBM25Retriever(
        nodes=[
            TextNode(
                text=chunk["text"],
                metadata={
                    "source": chunk["source"],
                    "heading": chunk["heading"],
                },
            )
            for chunk in chunks
        ],
        bm25=bm25,
    )

    haystack = HaystackBM25Retriever(
        documents=[
            HaystackDocument(
                content=chunk["text"],
                meta={
                    "source": chunk["source"],
                    "heading": chunk["heading"],
                },
            )
            for chunk in chunks
        ],
        bm25=bm25,
    )

    dspy.configure(
        lm=DummyLM([{"answer": "（DummyLM 占位答案）"}]),
        rm=Bm25RM(chunks, bm25),
    )
    dspy_retrieve = dspy.Retrieve(k=TOP_K)
    return {
        "Custom": (custom, "custom", adapter_lines(CustomBM25Retriever)),
        "LangChain": (
            langchain,
            "langchain",
            adapter_lines(LangChainBM25Retriever),
        ),
        "LlamaIndex": (
            llama,
            "llama",
            adapter_lines(LlamaIndexBM25Retriever),
        ),
        "Haystack": (
            haystack,
            "haystack",
            adapter_lines(HaystackBM25Retriever),
        ),
        "DSPy": (
            dspy_retrieve,
            "dspy",
            sum(
                adapter_lines(cls)
                for cls in (Bm25RM, RAGSignature, RAGModule)
            ),
        ),
    }


def adapter_lines(cls: type) -> int:
    source = inspect.getsource(cls)
    return len([line for line in source.splitlines() if line.strip()])


def retrieve_sources(retriever: Any, kind: str, query: str, text_to_source: dict[str, str]) -> list[str]:
    if kind == "custom":
        results = retriever.search(query, TOP_K)
        return [source_of(result, kind, text_to_source) for result in results]
    if kind == "langchain":
        results = retriever.invoke(query)
        return [source_of(result, kind, text_to_source) for result in results]
    if kind == "haystack":
        results = retriever.run(query=query, top_k=TOP_K)["documents"]
        return [source_of(result, kind, text_to_source) for result in results]
    if kind == "dspy":
        results = retriever(query).passages
        return [source_of(result, kind, text_to_source) for result in results]
    results = retriever.retrieve(query)
    return [source_of(result, kind, text_to_source) for result in results]


def main() -> None:
    chunks = load_chunks()
    eval_set = load_eval()
    bm25 = BM25(
        [tokenize(chunk["text"]) + tokenize(chunk["heading"]) for chunk in chunks]
    )
    retrievers = build_retrievers(chunks, bm25)
    text_to_source = {chunk["text"]: chunk["source"] for chunk in chunks}

    print("=" * 84)
    print("环境")
    print("=" * 84)
    print(f"分块数：{len(chunks)}，评测查询：{len(eval_set)}")
    print(f"已安装依赖数：{len(list(importlib.metadata.distributions()))}")
    for package in (
        "langchain-core",
        "llama-index-core",
        "haystack-ai",
        "dspy",
        "numpy",
        "openai",
    ):
        try:
            print(f"  {package}: {importlib.metadata.version(package)}")
        except importlib.metadata.PackageNotFoundError:
            print(f"  {package}: not installed")

    print("\n" + "=" * 84)
    print("检索质量（都共用同一个 BM25，应完全一致）")
    print("=" * 84)
    print(f"{'实现':<14} {'hit@4':>8} {'adapter 代码行':>14}")
    print("-" * 44)

    for name, (retriever, kind, lines) in retrievers.items():
        hits = 0
        for item in eval_set:
            sources = retrieve_sources(
                retriever, kind, item["query"], text_to_source
            )
            hits += item["source"] in sources
        print(
            f"{name:<14} {hits / len(eval_set):>7.0%} {lines:>14}"
        )

    print("\n" + "=" * 84)
    print(f"调用延迟（{TIMING_ROUNDS} 次循环）")
    print("=" * 84)
    queries = [item["query"] for item in eval_set]
    print(f"{'实现':<14} {'平均延迟':>12} {'相对开销':>10}")
    print("-" * 40)

    baseline_ms = None
    for name, (retriever, kind, _) in retrievers.items():
        started = time.perf_counter()
        for round_index in range(TIMING_ROUNDS):
            query = queries[round_index % len(queries)]
            if kind == "custom":
                retriever.search(query, TOP_K)
            elif kind == "langchain":
                retriever.invoke(query)
            elif kind == "haystack":
                retriever.run(query=query, top_k=TOP_K)
            elif kind == "dspy":
                retriever(query)
            else:
                retriever.retrieve(query)
        elapsed_ms = (time.perf_counter() - started) / TIMING_ROUNDS * 1000
        if baseline_ms is None:
            baseline_ms = elapsed_ms
        print(
            f"{name:<14} {elapsed_ms:>10.3f}ms "
            f"{elapsed_ms / baseline_ms:>9.2f}×"
        )

    print("\n" + "=" * 84)
    print("同一查询的 Top-1 对比")
    print("=" * 84)
    query = eval_set[0]["query"]
    print(f"查询：{query}")
    for name, (retriever, kind, _) in retrievers.items():
        sources = retrieve_sources(retriever, kind, query, text_to_source)
        print(f"  {name:<12} {sources[0]}")

    print("\n" + "=" * 84)
    print("DSPy 程序契约（DummyLM，离线验证）")
    print("=" * 84)
    program = RAGModule()
    prediction = program(question=query)
    print(f"  RAGModule(question=...).answer = {prediction.answer}")
    print(
        "  流程：dspy.Retrieve(k=4) -> Prediction(passages) -> "
        "dspy.Predict(RAGSignature) -> Prediction(answer)"
    )

    print(
        "\n说明：\n"
        "1. 检索质量完全一致，因为底层是同一个 BM25；\n"
        "2. 框架提供的是契约、集成和生态，不是检索算法本身；\n"
        "3. Haystack 用 @component/@output_types 和 run() 契约，可接入 Pipeline；\n"
        "4. DSPy 的核心是 Signature/Module/优化器，检索通过 RetrieverModel 接入，\n"
        "   本课用 DummyLM 只验证契约，不比较真实 LLM 生成延迟；\n"
        "5. LangChain/LlamaIndex/Haystack 会引入额外传递依赖；\n"
        "6. 小管道手写更可控；需要多模型/多向量库/trace/Agent/自动优化时框架更省事；\n"
        "7. 选型要算依赖、升级、调试和锁定成本，不只看 demo 行数。"
    )


if __name__ == "__main__":
    main()
