"""Lesson 01：变更检测 —— content_hash + version

不建索引，只回答一个问题：
「这一轮到底有哪些文档新增、修改、删除了？」

做法：
- 每个文档算 SHA-256 内容哈希
- 与上一版本 manifest 比较
- 哈希相同 = 未变；哈希不同 = 修改；新文件 = 新增；消失的文件 = 删除
- 修改的文档版本号 +1

运行：
    uv run python 01_change_detection.py
"""

from incremental_store import BASE_DIR, IncrementalStore

WORKSPACE = BASE_DIR / "workspace" / "lesson01"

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


def show_scan(title: str, changes: dict, previous: dict | None = None) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)
    print(
        f"新增 {len(changes['added'])} 篇，"
        f"修改 {len(changes['modified'])} 篇，"
        f"删除 {len(changes['deleted'])} 篇"
    )
    print(
        f"\n{'文档':<32} {'版本':>4} {'hash':<12} {'状态':<6} {'更新时间'}"
    )
    print("-" * 78)

    action_map = {}
    for doc_id in changes["added"]:
        action_map[doc_id] = "新增"
    for doc_id in changes["modified"]:
        action_map[doc_id] = "修改"

    for doc_id, meta in sorted(changes["documents"].items()):
        action = action_map.get(doc_id, "未变")
        print(
            f"{doc_id:<32} v{meta['version']:<3} "
            f"{meta['content_hash'][:10]:<12} {action:<6} {meta['updated_at']}"
        )
    for doc_id in changes["deleted"]:
        print(f"{doc_id:<32} {'-':>4} {'-':<12} {'删除':<6} -")


def main() -> None:
    store = IncrementalStore(WORKSPACE)
    store.reset()

    initial = store.scan()
    show_scan("初始状态（全部是新增）", initial)
    store.save_manifest(initial["documents"])

    old_09 = initial["documents"]["09-hybrid-search.md"]

    # 模拟一次真实更新：改一篇、加一篇、删一篇
    store.append_doc("09-hybrid-search.md", APPEND_TO_09)
    store.write_doc("17-incremental-updates.md", NEW_DOC)
    store.delete_doc("16-fine-tuning-vs-rag.md")

    updated = store.scan()
    show_scan("更新后的变更集", updated)

    new_09 = updated["documents"]["09-hybrid-search.md"]
    print("\n" + "=" * 78)
    print("09-hybrid-search.md 的变化")
    print("=" * 78)
    print(f"  旧 hash：{old_09['content_hash']}")
    print(f"  新 hash：{new_09['content_hash']}")
    print(f"  版本：v{old_09['version']} → v{new_09['version']}")
    print(
        f"  哈希是否变化：{old_09['content_hash'] != new_09['content_hash']}"
    )

    print("\n说明：")
    print("1. 变更检测只依赖内容，不依赖文件名或修改时间；")
    print("2. 未变化的文档 version 保持不变，更新时可以直接复用向量；")
    print("3. 删除的文档会从新版本 manifest 中消失。")
    print("4. 下一步（Lesson 02）会根据这个变更集做增量建索引。")


if __name__ == "__main__":
    main()
