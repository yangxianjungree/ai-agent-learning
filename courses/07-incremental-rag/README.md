# Course 07：增量索引与知识更新

前六门课基本都是"建一次索引，检索很多次"。
本课程补上数据生命周期：**文档/代码变化后，如何安全、便宜、可验证地更新索引。**

## 核心概念

- **变更检测**：content_hash / git diff / CDC / webhook
- **增量索引**：只重算变化的分块和 embedding，复用未变化部分
- **upsert / delete / tombstone**：新增、修改、删除的索引语义
- **版本化索引**：每次更新生成新版本，alias 原子切换
- **蓝绿发布**：shadow index 后台构建、验证、切换、回滚
- **缓存失效**：缓存 key 带 index_version
- **CRUD / freshness / regression 测试**：更新是否真的生效且没有退化
- **代码符号级更新**：AST 切分、符号 ID、按符号复用向量

## 课程

| # | 文件 | 主题 |
| - | ---- | ---- |
| 01 | `01_change_detection.py` | content_hash + version 检测新增/修改/删除 |
| 02 | `02_incremental_index.py` | 增量建索引：复用向量，对比更新前后检索 |
| 03 | `03_crud_tests.py` | Insert / Update / Delete / Regression / Freshness 测试 |
| 04 | `04_blue_green.py` | 后台构建、alias 原子切换、缓存失效、回滚 |
| 05 | `05_code_symbols.py` | 代码 AST 符号级增量更新 |
| 06 | `06_update_checklist.md` | 知识更新生产检查清单 |

公共模块：

- `incremental_store.py`：manifest、版本化 chunks/vectors、alias、增量构建、检索
- `rag_common.py` / `dense_retrieval.py`：从 Course 02 复制
- `data/`：16 篇种子文档（从 Course 02 复制）
- `eval_queries.json`：回归测试使用

## 环境

```bash
brew services start ollama
uv sync
```

- 生成模型：`qwen3:8b`（本课程基本只用 embedding）
- Embedding：`qwen3-embedding:0.6b`（1024 维）

## 运行

```bash
cd courses/07-incremental-rag
uv run python 01_change_detection.py
uv run python 02_incremental_index.py
uv run python 03_crud_tests.py
uv run python 04_blue_green.py
uv run python 05_code_symbols.py
```

每次运行都会在 `workspace/` 下重建自己的工作区，互不影响。
`workspace/` 已加入 `.gitignore`。

## 课程进度

| # | 状态 |
| - | ---- |
| 01 变更检测 | ✅ 可运行 |
| 02 增量建索引 | ✅ 可运行 |
| 03 CRUD 测试 | ✅ 可运行 |
| 04 蓝绿切换 | ✅ 可运行 |
| 05 代码符号更新 | ✅ 可运行 |
| 06 检查清单 | ✅ 已完成 |

## 每课要搞懂的问题

1. **变更检测**：为什么内容哈希比 mtime 可靠？版本号什么时候推进？
2. **增量索引**：哪些分块可以复用向量？删除文档时索引里要清理什么？
3. **CRUD 测试**：Insert/Update/Delete/Regression/Freshness 各自防的是什么事故？
4. **蓝绿切换**：为什么不能直接在原索引上覆盖？缓存如何失效？
5. **代码更新**：AST 符号级更新比整文件更新好在哪里？符号 ID 要带哪些元数据？
