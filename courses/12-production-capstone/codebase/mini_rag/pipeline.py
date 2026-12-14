"""最小的检索与回答管道。"""


class Retriever:
    """封装 BM25 与分词器的检索器。"""

    def __init__(self, bm25, tokenizer):
        self.bm25 = bm25
        self.tokenizer = tokenizer

    def search(self, query, k=5):
        """返回与查询最相关的前 k 个文档。"""
        tokens = self.tokenizer(query)
        return self.bm25.top_k(tokens, k)


def answer(query, contexts):
    """把检索结果拼成回答上下文的简单函数。"""
    if not contexts:
        return "没有找到相关资料。"
    joined = "\n".join(contexts)
    return f"问题：{query}\n资料：\n{joined}"
