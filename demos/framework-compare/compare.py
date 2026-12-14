"""同一套 BM25 检索：自写契约 vs LangChain vs LlamaIndex

目的不是比较检索质量（三者共用同一个 BM25），而是比较：
- 适配代码量
- 依赖数量
- 调用延迟
- 接口/生态带来的抽象成本

运行：
    uv run python compare.py
"""

import importlib.metadata
import inspect
import time
from dataclasses import dataclass
from typing import Any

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


def source_of(item: Any, kind: str) -> str:
    if kind == "custom":
        return item.source
    if kind == "langchain":
        return item.metadata["source"]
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
    return {"Custom": (custom, "custom"), "LangChain": (langchain, "langchain"), "LlamaIndex": (llama, "llama")}


def adapter_lines(cls: type) -> int:
    source = inspect.getsource(cls)
    return len([line for line in source.splitlines() if line.strip()])


def main() -> None:
    chunks = load_chunks()
    eval_set = load_eval()
    bm25 = BM25(
        [tokenize(chunk["text"]) + tokenize(chunk["heading"]) for chunk in chunks]
    )
    retrievers = build_retrievers(chunks, bm25)

    print("=" * 84)
    print("环境")
    print("=" * 84)
    print(f"分块数：{len(chunks)}，评测查询：{len(eval_set)}")
    print(f"已安装依赖数：{len(list(importlib.metadata.distributions()))}")
    for package in ("langchain-core", "llama-index-core", "numpy", "openai"):
        try:
            print(f"  {package}: {importlib.metadata.version(package)}")
        except importlib.metadata.PackageNotFoundError:
            print(f"  {package}: not installed")

    print("\n" + "=" * 84)
    print("检索质量（三者共用同一个 BM25，应完全一致）")
    print("=" * 84)
    print(f"{'实现':<14} {'hit@4':>8} {'adapter 代码行':>14}")
    print("-" * 44)

    for name, (retriever, kind) in retrievers.items():
        hits = 0
        for item in eval_set:
            if kind == "custom":
                results = retriever.search(item["query"], TOP_K)
            elif kind == "langchain":
                results = retriever.invoke(item["query"])
            else:
                results = retriever.retrieve(item["query"])
            sources = [source_of(result, kind) for result in results]
            hits += item["source"] in sources
        cls = type(retriever)
        print(
            f"{name:<14} {hits / len(eval_set):>7.0%} "
            f"{adapter_lines(cls):>14}"
        )

    print("\n" + "=" * 84)
    print(f"调用延迟（{TIMING_ROUNDS} 次循环）")
    print("=" * 84)
    queries = [item["query"] for item in eval_set]
    print(f"{'实现':<14} {'平均延迟':>12} {'相对开销':>10}")
    print("-" * 40)

    baseline_ms = None
    for name, (retriever, kind) in retrievers.items():
        started = time.perf_counter()
        for round_index in range(TIMING_ROUNDS):
            query = queries[round_index % len(queries)]
            if kind == "custom":
                retriever.search(query, TOP_K)
            elif kind == "langchain":
                retriever.invoke(query)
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
    for name, (retriever, kind) in retrievers.items():
        if kind == "custom":
            result = retriever.search(query, 1)[0]
            source = result.source
        elif kind == "langchain":
            result = retriever.invoke(query)[0]
            source = result.metadata["source"]
        else:
            result = retriever.retrieve(query)[0]
            source = result.node.metadata["source"]
        print(f"  {name:<12} {source}")

    print(
        "\n说明：\n"
        "1. 检索质量完全一致，因为底层是同一个 BM25；\n"
        "2. 框架提供的是契约、集成和生态，不是检索算法本身；\n"
        "3. LangChain/LlamaIndex 会引入大量传递依赖；\n"
        "4. 小管道手写更可控；需要多模型/多向量库/trace/Agent 时框架更省事；\n"
        "5. 选型要算依赖、升级、调试和锁定成本，不只看 demo 行数。"
    )


if __name__ == "__main__":
    main()
