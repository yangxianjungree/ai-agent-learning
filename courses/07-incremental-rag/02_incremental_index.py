"""Lesson 02：增量建索引 —— 只重算变化的分块

流程：
1. 从 16 篇种子文档构建 v1（全部 embedding）
2. 改一篇、加一篇、删一篇
3. 构建 v2：未变化的分块复用 v1 向量，只计算新增/修改的分块
4. 对比更新前后的检索结果

运行：
    uv run python 02_incremental_index.py
"""

from incremental_store import BASE_DIR, IncrementalStore

WORKSPACE = BASE_DIR / "workspace" / "lesson02"

NEW_DOC = """# 增量索引与知识更新

## 变更检测
对每篇文档计算内容哈希（content_hash），与上一版本比较，识别新增、修改和删除。
文件修改时间只能辅助判断，内容哈希更可靠。

## 只重算变化的分块
未变化的文档和分块直接复用已有向量；只有新增或修改的分块重新计算 embedding。
这样可以显著降低更新成本。

## 版本化索引
每次更新生成新的索引版本，通过别名原子切换；旧版本保留用于回滚。
"""

APPEND_TO_09 = """
## 自适应 k
RRF 的 k 值可以按查询类型自适应调整：精确查询用较小的 k，语义查询用较大的 k。
"""

QUERIES = [
    "增量索引如何只重算变化的分块？",
    "RRF 的 k 值可以怎样调整？",
    "什么时候应该用 RAG，什么时候用微调？",
]


def show_results(store: IncrementalStore, tag: str) -> None:
    print("\n" + "=" * 78)
    print(f"{tag}（活动版本：{store.active_version()}）")
    print("=" * 78)
    for query in QUERIES:
        results = store.search(query, 3)
        print(f"\n问题：{query}")
        for rank, (score, chunk) in enumerate(results, 1):
            snippet = chunk["text"].replace("\n", " ")[:70]
            print(
                f"  {rank}. {score:.3f}  {chunk['source']} "
                f"«{chunk['heading']}»"
            )
            print(f"     {snippet}…")


def main() -> None:
    store = IncrementalStore(WORKSPACE)
    store.reset()

    v1 = store.build_version(activate=True)
    print("=" * 78)
    print("构建 v1")
    print("=" * 78)
    print(f"  文档数：{len(v1['changes']['documents'])}")
    print(f"  分块数：{v1['chunk_count']}")
    print(f"  计算 embedding：{v1['computed']}")
    print(f"  复用 embedding：{v1['reused']}")

    show_results(store, "更新前")

    # 模拟更新
    store.append_doc("09-hybrid-search.md", APPEND_TO_09)
    store.write_doc("17-incremental-updates.md", NEW_DOC)
    store.delete_doc("16-fine-tuning-vs-rag.md")

    v2 = store.build_version(activate=True)
    changes = v2["changes"]
    print("\n" + "=" * 78)
    print("构建 v2（增量）")
    print("=" * 78)
    print(f"  新增：{changes['added']}")
    print(f"  修改：{changes['modified']}")
    print(f"  删除：{changes['deleted']}")
    print(f"  分块数：{v2['chunk_count']}（v1 为 {v1['chunk_count']}）")
    print(f"  计算 embedding：{v2['computed']}")
    print(f"  复用 embedding：{v2['reused']}")
    print(
        f"  向量总量：{v2['reused'] + v2['computed']}，"
        f"复用率 {v2['reused'] / max(v2['chunk_count'], 1):.1%}"
    )

    show_results(store, "更新后")

    print("\n说明：")
    print("1. v2 只计算了变化分块的 embedding，其余复用了 v1 的向量；")
    print("2. 新增文档 17 出现在检索结果中，旧文档 16 不再出现；")
    print("3. 09 文档新增的「自适应 k」小节可以被检索到；")
    print("4. v1 仍保留在 versions/ 下，可用于回滚（Lesson 04）。")


if __name__ == "__main__":
    main()
