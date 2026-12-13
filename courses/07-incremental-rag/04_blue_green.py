"""Lesson 04：蓝绿索引与缓存失效

流程：
1. v1 对外服务
2. 修改文档，在后台构建 v2（activate=False），此时 alias 仍指向 v1
3. 验证 v2，通过后原子切换 alias → v2
4. 缓存 key 带 index_version，切换后自动失效；旧缓存清理
5. 回滚：alias 切回 v1，检索结果恢复旧内容

运行：
    uv run python 04_blue_green.py
"""

from incremental_store import BASE_DIR, IncrementalStore

WORKSPACE = BASE_DIR / "workspace" / "lesson04"

APPEND_TO_09 = """
## 自适应 k
RRF 的 k 值可以按查询类型自适应调整：精确查询用较小的 k，语义查询用较大的 k。
"""

QUERY = "RRF 的 k 值可以怎样调整？"


def serve(
    store: IncrementalStore,
    cache: dict,
    query: str,
) -> tuple[list[tuple[float, dict]], str]:
    active = store.active_version()
    key = (active, query)
    if key in cache:
        return cache[key], "cache"
    results = store.search(query, 3)
    cache[key] = results
    return results, "fresh"


def show(
    store: IncrementalStore,
    tag: str,
    results: list[tuple[float, dict]],
    source: str,
) -> None:
    print(f"\n[{tag}] 来源：{source}，活动版本：{store.active_version()}")
    for rank, (_, chunk) in enumerate(results, 1):
        snippet = chunk["text"].replace("\n", " ")[:64]
        print(
            f"  {rank}. {chunk['source']} «{chunk['heading']}»\n"
            f"     {snippet}…"
        )


def main() -> None:
    store = IncrementalStore(WORKSPACE)
    store.reset()

    v1 = store.build_version(activate=True)
    cache: dict = {}

    print("=" * 78)
    print("蓝绿索引演示")
    print("=" * 78)
    print(f"v1 已激活，分块数：{v1['chunk_count']}")

    results, source = serve(store, cache, QUERY)
    show(store, "v1 首次请求", results, source)

    results, source = serve(store, cache, QUERY)
    show(store, "v1 再次请求", results, source)

    # 后台更新
    store.append_doc("09-hybrid-search.md", APPEND_TO_09)
    v2 = store.build_version(activate=False)

    print("\n" + "=" * 78)
    print("后台构建 v2（尚未切换）")
    print("=" * 78)
    print(f"  v2 分块数：{v2['chunk_count']}")
    print(f"  嵌入复用 {v2['reused']} / 计算 {v2['computed']}")
    print(f"  当前活动版本仍是：{store.active_version()}")

    results, source = serve(store, cache, QUERY)
    show(store, "v1 仍对外服务", results, source)

    v2_results = store.search(QUERY, 3, version=v2["version"])
    print("\n[v2 内部验证]")
    for rank, (_, chunk) in enumerate(v2_results, 1):
        snippet = chunk["text"].replace("\n", " ")[:64]
        print(f"  {rank}. {chunk['source']} «{chunk['heading']}»")
        print(f"     {snippet}…")
    validation_ok = any("自适应" in chunk["text"] for _, chunk in v2_results)
    print(f"  v2 验证结果：{'PASS' if validation_ok else 'FAIL'}")

    if not validation_ok:
        print("\n验证失败：不切换索引。")
        return

    # 原子切换
    store.activate(v2["version"])
    results, source = serve(store, cache, QUERY)
    show(store, "切换到 v2 后", results, source)

    # 清理旧版本缓存
    active = store.active_version()
    stale_keys = [key for key in cache if key[0] != active]
    for key in stale_keys:
        cache.pop(key, None)
    print(f"\n清理旧缓存：{len(stale_keys)} 条（key 中带 index_version）")

    # 回滚
    store.activate(v1["version"])
    results, source = serve(store, cache, QUERY)
    show(store, "回滚到 v1 后", results, source)

    print("\n" + "=" * 78)
    print("alias 历史")
    print("=" * 78)
    print(f"  {store.alias_info()}")
    print(
        "\n说明：\n"
        "1. 新索引在后台构建，不影响 v1 对外服务；\n"
        "2. alias 用 os.replace 原子切换，查询侧不会看到半更新状态；\n"
        "3. 缓存 key 带 index_version，切换后旧缓存自然失效；\n"
        "4. 出问题可以立即把 alias 切回旧版本。"
    )


if __name__ == "__main__":
    main()
