# Course 03：RAG 演进史

沿着"上一代方法解决了什么问题"的主线，从 Naive RAG 一路走到 LLM Wiki。
每个阶段配迷你实现，并在**同一套语料和评测集**上做对比。

## 演进线

| 阶段 | 代表方法 | 解决的问题 | 对应课程 |
| ---- | -------- | -------- | -------- |
| Naive RAG（2020） | BM25 / DPR / RAG / RETRO / FiD | 知识截止、幻觉 | Course 02 |
| Advanced RAG（2023–24） | Multi-Query、HyDE、混合检索、重排、Self-RAG、CRAG | 查询表达差、一次检索不够、检索质量不可控 | Lesson 01 起 |
| Embedding-free 分支（2026） | SAG2：BM25 + JEV 决策模型 + 词项扩展 | 降低索引成本、查询时筛选多跳证据 | Lesson 08 |
| GraphRAG（2024–25） | 知识图谱、社区摘要、LightRAG、HippoRAG | 多跳、全局性、关系型问题 | Lesson 02、09 |
| Ontology / AutoRAG / Agentic（2024–26） | 本体约束、Adaptive-RAG、AutoRAG、Agentic RAG | 歧义与结构约束、人工调参、自主检索 | Lesson 03–05 |
| LLM Wiki / 知识编译（2025–26） | LLM 生成维护的结构化 wiki、DeepWiki | 读时检索的碎片化与延迟 | Lesson 06 |

贯穿始终：检索与答案评测（BEIR / KILT / RAGAS / FRAMES 的思路）。

## 语料与评测

为遵守仓库的目录隔离规则，本课程**复制**了 Course 02 的：

- `data/`：16 篇中文 AI 主题文档
- `eval_queries.json`：16 条查询，标注预期来源 + 章节 gold 文本

共用同一套语料和评测集，方便横向比较每一代方法。

## 环境

```bash
brew services start ollama
uv sync
```

模型沿用：

- 生成：`qwen3:8b`
- Embedding：`qwen3-embedding:0.6b`（1024 维）

`rag_common.py`（分块 / BM25 / 评测）和 `dense_retrieval.py`（embedding / 向量索引）从 Course 02 复制而来。

## 课程进度

| # | 文件 | 主题 | 状态 |
| - | ---- | ---- | ---- |
| 01 | `01_advanced_rag.py` | Advanced RAG：Multi-Query / HyDE 查询变换 | ✅ 可运行 |
| 02 | `02_graph_rag.py` | GraphRAG 迷你实现：实体关系图 + 社区摘要 + 邻域检索 | ✅ 可运行 |
| 03 | `03_ontology_rag.py` | Ontology RAG：本体约束抽取 + 类型化关系查询 | ✅ 可运行 |
| 03b | `03b_ontology_strict.py` | 严格本体：domain/range、is_a 推理、逆关系、一致性检查 | ✅ 可运行 |
| 04 | `04_autorag.py` | AutoRAG：自动搜索分块 / 检索器 / RRF 配置（含 dev/test） | ✅ 可运行 |
| 05 | `05_agentic_rag.py` | Agentic RAG：混合检索 + 本体关系工具，自主多轮调用 | ✅ 可运行 |
| 06 | `06_llm_wiki.py` | LLM Wiki：把语料编译成结构化知识页并基于 wiki 回答 | ✅ 可运行 |
| 08 | `08_sag2_lite.py` | SAG2-lite：BM25 + 本地证据评分 + 词项扩展（无嵌入分支） | ✅ 可运行 |
| 09 | `09_hippo_light_rag.py` | HippoRAG-lite（PPR）与 LightRAG-lite（双级关键词） | ✅ 可运行 |
| 07 | `07_timeline.md` | 演进时间线复盘与选型决策表 | ✅ 已完成 |

## 已验证的结果：Lesson 09 图检索

复用 Lesson 02 的 160 条三元组、206 个实体，在 5 条多跳查询上比较
top-4 来源覆盖率与来源 MRR：

| 方法 | 平均覆盖率 | 来源 MRR | 覆盖 100% 的查询数 |
| ---- | ---------- | -------- | ------------------ |
| Dense | **100%** | **0.672** | **5/5** |
| HippoRAG-lite | 90% | 0.594 | 4/5 |
| LightRAG-lite | 90% | 0.622 | 4/5 |

- HippoRAG-lite：查询实体链接（字符串命中）→ 个性化 PageRank → passage 排名；
  在“上下文/RAG”查询上漏掉 `03-context-management.md`（50% 覆盖）；
- LightRAG-lite：qwen3 抽取 low/high 两级关键词 → 实体/关系/文档检索 + RRF；
  在“Agent 权限/MCP”查询上漏掉 `14-safety.md`（50% 覆盖）；
- 16 篇语料 + top-4 太小，Dense 已接近天花板；本课展示的是机制和失败模式，
  不能推断大规模语料下图检索一定更差；
- 真实 HippoRAG 还会用 embedding/同义边做实体链接，LightRAG 还会做增量图与全局摘要。

## 每课要搞懂的问题

1. **Advanced RAG**：查询改写真的能提升检索吗？Multi-Query 和 HyDE 各自适合什么查询？
2. **GraphRAG**：什么情况下图检索优于向量检索？构建图谱的代价是什么？
3. **Ontology**：本体约束能拒绝哪些抽取错误？schema 过窄会漏掉什么？
4. **严格本体**：domain/range 拒绝了哪些三元组？`is_a` 推理救回了什么？为什么约束越强召回越低？
5. **AutoRAG**：为什么必须留独立测试集？dev 第一为什么可能过拟合？
5. **Agentic RAG**：模型自主选择检索工具，和固定流程相比多了什么、贵在哪里？
6. **LLM Wiki**：写时编译和读时检索，各自的成本与适用场景是什么？
7. **时间线**：面对新方法，如何判断它解决了哪一代的瓶颈？
8. **SAG2-lite**：为什么证据判断可以放在查询时？词项扩展弥补了词法检索的什么短板？
9. **HippoRAG/LightRAG**：PPR 为什么能把查询实体传播到多跳文档？
   LightRAG 的 low/high 关键词分别查什么？小语料上为什么图检索未必优于 Dense？
