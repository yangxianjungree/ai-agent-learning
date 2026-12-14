# Course 08：自进化 Agent 与 RSI

从 RAG / Agent 走向"系统修改自己"：重点不是让模型随意改代码，而是搭建一套
**有界、可评测、可版本化、可回滚** 的自我修改基础设施。

## 核心概念

- **RSI（Recursive Self-Improvement）**：系统改进自身组件（数据/产物、harness、权重）
- **版本化产物**：content hash、parent lineage、evidence、cost
- **Harness 变异**：prompt、工具、记忆、工作流、检索配置的变化
- **本体演化**：schema 变严后的迁移、重验证、回归
- **评测门禁**：变异必须过评测才能被接受
- **评估器隔离**：变异不能修改评测器/评测集
- **审计与回滚**：拒绝记录、血缘链、任意祖先版本回滚

## 课程

| # | 文件 | 主题 |
| - | ---- | ---- |
| 01 | `01_artifact_store.py` | 版本化产物：content hash + lineage + evidence + cost |
| 02 | `02_harness_mutation.py` | harness 变异：提案 → 评测 → 接受/拒绝 |
| 03 | `03_ontology_evolution.py` | 本体演化：schema v1→v2、迁移、重验证 |
| 04 | `04_rsi_loop.py` | 最小 RSI 循环：policy + 评测 + 血缘 + 回滚 |
| 05 | `05_guardrails.md` | 自进化 Agent 的安全边界与落地清单 |

公共模块：

- `artifact_store.py`：不可变版本存储 + 血缘查询
- `harness_eval.py`：BM25 / Dense / Hybrid 检索配置评测
- `rag_common.py` / `dense_retrieval.py`：从 Course 02 复制
- `data/` / `eval_queries.json`：16 篇语料 + 16 条评测查询

## 环境

```bash
brew services start ollama
uv sync
```

- Embedding：`qwen3-embedding:0.6b`（本课程主要用检索评测）
- 不调用生成模型；所有实验可重复

## 运行

```bash
cd courses/08-self-evolving-agents
uv run python 01_artifact_store.py
uv run python 02_harness_mutation.py
uv run python 03_ontology_evolution.py
uv run python 04_rsi_loop.py
```

每个 lesson 在 `workspace/` 下独立重建，`workspace/` 已 gitignore。

## 课程进度

| # | 状态 |
| - | ---- |
| 01 版本化产物 | ✅ 可运行 |
| 02 harness 变异 | ✅ 可运行 |
| 03 本体演化 | ✅ 可运行 |
| 04 RSI 循环 | ✅ 可运行 |
| 05 安全边界 | ✅ 已完成 |

## 每课要搞懂的问题

1. **版本化产物**：为什么版本号要来自内容哈希？parent lineage 解决了什么？
2. **harness 变异**：哪些修改算 harness？为什么变异不能直接生效？
3. **本体演化**：schema 变严后旧数据怎么办？迁移策略为什么要版本化？
4. **RSI 循环**：为什么评估器必须隔离？如何防止系统改考题？
5. **边界**：什么情况下才值得让系统自我修改，而不是人工改？
