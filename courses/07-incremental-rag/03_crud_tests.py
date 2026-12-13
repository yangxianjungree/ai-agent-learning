"""Lesson 03：知识更新的 CRUD / freshness / regression 测试

一次更新是否成功，不能只看「索引建完了」：
- Insert：新增文档后，相关问题能检索到
- Update：修改文档后，新内容能检索到
- Delete：删除后，相关内容不可检索
- Regression：原有评测集不能明显退化
- Freshness：版本号和时间戳必须推进

本课用 BM25 在活动索引的分块上做确定性测试。

运行：
    uv run python 03_crud_tests.py
"""

import sys

from incremental_store import BASE_DIR, IncrementalStore
from rag_common import BM25, load_eval, match_rank, tokenize

WORKSPACE = BASE_DIR / "workspace" / "lesson03"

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


def active_chunks(store: IncrementalStore) -> list[dict]:
    chunks, _, _ = store.load_version()
    return chunks


def build_bm25(chunks: list[dict]) -> BM25:
    return BM25(
        [tokenize(chunk["text"]) + tokenize(chunk["heading"]) for chunk in chunks]
    )


def search_chunks(
    store: IncrementalStore, query: str, k: int = 5
) -> list[dict]:
    chunks = active_chunks(store)
    index = build_bm25(chunks)
    return [chunks[idx] for _, idx in index.top_k(query, k)]


def evaluate(chunks: list[dict]) -> dict:
    index = build_bm25(chunks)
    eval_set = load_eval()
    hit1 = hit4 = 0
    mrr = 0.0
    for item in eval_set:
        ranked = index.top_k(item["query"], len(chunks))
        rank = match_rank(ranked, chunks, item)
        if rank:
            hit1 += rank == 1
            hit4 += rank <= 4
            mrr += 1.0 / rank
    n = len(eval_set)
    return {
        "hit@1": hit1 / n,
        "hit@4": hit4 / n,
        "MRR": mrr / n,
    }


def main() -> None:
    store = IncrementalStore(WORKSPACE)
    store.reset()

    v1 = store.build_version(activate=True)
    baseline = evaluate(active_chunks(store))

    tests: list[tuple[str, bool, str]] = []

    # 1. Insert
    store.write_doc("17-incremental-updates.md", NEW_DOC)
    v2 = store.build_version(activate=True)
    inserted = search_chunks(store, "增量索引如何只重算变化的分块？")
    insert_ok = any(
        chunk["source"] == "17-incremental-updates.md" for chunk in inserted
    )
    tests.append(
        (
            "insert 新增文档可检索",
            insert_ok,
            f"{v2['version']} top 来源：{[c['source'] for c in inserted]}",
        )
    )

    # 2. Update
    store.append_doc("09-hybrid-search.md", APPEND_TO_09)
    v3 = store.build_version(activate=True)
    updated = search_chunks(store, "RRF 的 k 值可以怎样调整？")
    update_ok = any(
        chunk["source"] == "09-hybrid-search.md"
        and "自适应" in chunk["text"]
        for chunk in updated
    )
    tests.append(
        (
            "update 新内容可检索",
            update_ok,
            f"{v3['version']} 新小节命中：{update_ok}",
        )
    )

    # 3. Delete
    store.delete_doc("17-incremental-updates.md")
    v4 = store.build_version(activate=True)
    deleted = search_chunks(store, "增量索引如何只重算变化的分块？")
    delete_ok = all(
        chunk["source"] != "17-incremental-updates.md" for chunk in deleted
    )
    tests.append(
        (
            "delete 删除内容不可检索",
            delete_ok,
            f"{v4['version']} top 来源：{[c['source'] for c in deleted]}",
        )
    )

    # 4. Regression
    final = evaluate(active_chunks(store))
    regression_ok = (
        baseline["hit@4"] - final["hit@4"] <= 0.02
        and baseline["MRR"] - final["MRR"] <= 0.02
    )
    tests.append(
        (
            "regression 原评测集不明显退化",
            regression_ok,
            f"hit@4 {baseline['hit@4']:.1%} → {final['hit@4']:.1%}，"
            f"MRR {baseline['MRR']:.3f} → {final['MRR']:.3f}",
        )
    )

    # 5. Freshness / versioning
    manifest = store.load_manifest(store.active_version() or "")
    doc09_version = manifest["09-hybrid-search.md"]["version"]
    alias_history = store.alias_info()["history"]
    freshness_ok = (
        doc09_version >= 2
        and "17-incremental-updates.md" not in manifest
        and alias_history == ["v1", "v2", "v3", "v4"]
    )
    tests.append(
        (
            "freshness 版本与时间推进",
            freshness_ok,
            f"09 v{doc09_version}，alias={alias_history}",
        )
    )

    print("=" * 78)
    print("知识更新测试")
    print("=" * 78)
    print(f"{'测试':<34} {'结果':<6} 详情")
    print("-" * 78)
    for name, passed, detail in tests:
        print(f"{name:<34} {'PASS' if passed else 'FAIL':<6} {detail}")

    print("\n" + "=" * 78)
    print("索引版本")
    print("=" * 78)
    print(f"  版本序列：{store.list_versions()}")
    print(f"  当前活动版本：{store.active_version()}")
    print(
        f"  v1 分块 {v1['chunk_count']}；"
        f"v4 分块 {v4['chunk_count']}"
    )
    print(
        f"  v2 嵌入复用 {v2['reused']} / 计算 {v2['computed']}；"
        f"v3 复用 {v3['reused']} / 计算 {v3['computed']}；"
        f"v4 复用 {v4['reused']} / 计算 {v4['computed']}"
    )

    if not all(passed for _, passed, _ in tests):
        print("\n门禁未通过：至少一项更新测试失败。")
        sys.exit(1)

    print("\n全部测试通过：可以发布新索引。")


if __name__ == "__main__":
    main()
