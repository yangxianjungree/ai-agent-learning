"""BM25 的迷你实现。"""

import math
from collections import Counter


class BM25:
    """经典 BM25 排序器。

    k1 控制词频饱和，默认 1.5；
    b 控制文档长度归一化，默认 0.75。
    """

    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.n_docs = len(docs)
        self.avg_len = sum(len(doc) for doc in docs) / max(1, self.n_docs)
        self.term_freqs = [Counter(doc) for doc in docs]

        doc_freq = Counter()
        for term_freq in self.term_freqs:
            doc_freq.update(term_freq.keys())
        self.idf = {
            term: math.log(1 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in doc_freq.items()
        }

    def score(self, query_tokens, index):
        """计算一个文档的 BM25 分数。"""
        term_freq = self.term_freqs[index]
        doc_len = len(self.docs[index])
        score = 0.0
        for term in set(query_tokens):
            if term not in term_freq:
                continue
            freq = term_freq[term]
            denominator = freq + self.k1 * (
                1 - self.b + self.b * doc_len / self.avg_len
            )
            score += (
                self.idf.get(term, 0.0)
                * (freq * (self.k1 + 1))
                / denominator
            )
        return score

    def top_k(self, query_tokens, k=5):
        """返回分数最高的前 k 个文档，按分数从高到低排序。"""
        scored = [
            (self.score(query_tokens, index), index)
            for index in range(self.n_docs)
        ]
        scored.sort(reverse=True)
        return scored[:k]
