"""多路检索结果的 RRF 融合。"""


def rrf_fuse(rankings, k=60, weights=None):
    """用倒数排名融合多路检索结果。

    rankings 是多个已排序列表，元素可以是 (score, doc) 或 doc；
    k 是平滑常数，默认 60；
    weights 是各路的权重，默认全部为 1。
    """
    if weights is None:
        weights = [1.0] * len(rankings)

    scores = {}
    for ranked, weight in zip(rankings, weights):
        for rank, item in enumerate(ranked, 1):
            doc = item[1] if isinstance(item, tuple) else item
            scores[doc] = scores.get(doc, 0.0) + weight / (k + rank)

    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
