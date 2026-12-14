# Course 11：领域 RAG 与 Capstone

不同数据源需要不同的检索方式：

- **文档**：Hybrid（BM25 + Dense + RRF）
- **代码**：按 AST 符号切分，检索函数/方法
- **表格**：text-to-SQL + 只读执行
- **图像**：caption + OCR 文本检索（轻量方案）
- **多源**：路由 + 统一契约 + 引用

本课程最后用一个 Capstone 把四种来源接进同一个助手，并讨论框架选型。

## 数据与代码库

为遵守仓库目录隔离规则，本课程自带：

- `data/`：16 篇 Markdown 语料（从 Course 02 复制）
- `eval_queries.json`：16 条 gold 查询
- `codebase/mini_rag/`：一个小型 Python 代码库（BM25、RRF、分块、管道）
- `data/metrics.csv`：10 行检索指标表
- `data/method_families.csv`：10 行方法类别/GPU 关联表（多表 SQL 用）
- `data/images.json` + `assets/*.svg`：3 张合成图（流程图、预算图、架构图）
- `rag_common.py` / `dense_retrieval.py` / `domain_utils.py`：检索与领域工具

## 环境

```bash
brew services start ollama
uv sync
```

- 生成：`qwen3:8b`
- Embedding：`qwen3-embedding:0.6b`（1024 维）
- SQL：Python 标准库 `sqlite3`

## 课程

| # | 文件 | 主题 |
| - | ---- | ---- |
| 01 | `01_code_rag.py` | 代码 RAG：固定窗口 vs AST 符号、BM25/Dense/Hybrid |
| 02 | `02_table_rag.py` | 表格 RAG：文本 top-k vs text-to-SQL |
| 03 | `03_multimodal_caption_rag.py` | 多模态：caption-only vs caption + OCR |
| 04 | `04_pipeline_contract.py` | 框架本质：Document/Retriever/Generator/Pipeline |
| 05 | `05_capstone.py` | 多源 RAG：文档/代码/表格/图像路由 |
| 06 | `06_framework_notes.md` | 框架对比与 Capstone 复盘 |
| 07 | `07_raft.py` | RAFT 风格 SFT 数据构造 + 干扰文档 prompt 级对照 |
| 08 | `08_multitable_sql.py` | 多表 SQL RAG：JOIN、聚合、表名白名单、失败重试 |
| 09 | `09_code_call_graph.py` | 代码调用图检索：AST 调用边、callers/callees/多跳 |

## 已验证的结果

### Lesson 01：代码 RAG

| 方案 | hit@1 | hit@4 | MRR |
| ---- | ----- | ----- | --- |
| 固定窗口 BM25 | 50% | 50% | 0.500 |
| AST BM25 | **100%** | **100%** | **1.000** |
| AST Dense | 67% | 100% | 0.792 |
| AST Hybrid | 83% | 100% | 0.917 |

3 条代码问答的关键词覆盖均为 100%。

结论：按函数/方法切分能保留签名、默认值和实现边界；固定窗口容易切断函数。

### Lesson 02：表格 RAG

10 行指标表，6 条问题（查找、聚合、过滤、差值）：

| 策略 | 正确率 |
| ---- | ------ |
| Naive text RAG（top-3 行） | 33% |
| SQL RAG（SELECT-only） | **100%** |

结论：表格的聚合、过滤、差值不能只靠文本 top-k；需要结构化查询。
SQL 生成必须做 SELECT-only 校验、只读连接和行数上限。

### Lesson 03：多模态 caption/OCR

| 策略 | 来源命中 | 答案正确 |
| ---- | -------- | -------- |
| Caption only | 100% | 25% |
| Caption + OCR | 100% | **75%** |

结论：

- caption 能找对图，但图里的数值/顺序可能不在 caption 里；
- 加入 OCR 文本后，Q4/差值等问题能答对；
- OCR 文本丢失坐标，“检索层下面”这类空间问题仍会答错，
  需要 layout-aware 解析或视觉模型（ColPali/CLIP）。

### Lesson 04：管道契约

同一套 `Document / Retriever / Generator / RAGPipeline` 契约下：

- BM25 Retriever 没找到 RRF 公式，回答“资料未提供”；
- Hybrid Retriever 找到公式，回答正确；
- 上层调用与 trace 不变，只替换了 Retriever。

结论：框架的核心是契约与可组合性，不是某个具体 API。

### Lesson 05：Capstone

8 条混合问题（2 文档 + 2 代码 + 2 表格 + 2 图像）：

| 指标 | 结果 |
| ---- | ---- |
| 路由准确率 | 100% |
| 来源命中 | 100% |
| 答案正确 | 100% |

说明：这是小样本流程验证，不代表生产可用；真实系统还要加权限、
trace、成本预算、缓存和回归评测。

### Lesson 06：框架笔记

对比 LangChain、LlamaIndex、Haystack、DSPy、RAGFlow、Dify、Semantic Kernel
的定位、强项、代价和选型维度，并给出 Capstone 的局限与下一步。

### Lesson 07：RAFT 风格数据与干扰实验

- 构造 16 条 RAFT 风格 SFT JSONL：问题 + 1 个 gold 分块 + 3 个跨来源 BM25 干扰分块
  + `##Reasoning` / `##Answer` / `引用：D#`；
- 8 条问题比较三种推理设置（gold-only / gold+4 干扰 / RAFT prompt+4 干扰）：

| 设置 | 答案正确率 | 平均 prompt 字符 | 引用正确 |
| ---- | ---------- | ---------------- | -------- |
| gold_only | 100% | 168.1 | — |
| standard + distractors | 100% | 637.6 | — |
| raft_prompt + distractors | 100% | 747.6 | 6/8 |

结论：

- 本课 16 篇语料上 qwen3 对 4 个跨来源干扰文档已较鲁棒，只改 prompt 没有质量增益；
- RAFT 真正的收益需要监督微调（训练模型学会忽略干扰并给出可验证引用）；
- 即使 RAFT prompt 要求引用，引用正确率也只有 6/8，引用需要额外校验；
- 干扰分块来自 BM25 高排名但跨来源的 hard negatives；
- 未实际微调 qwen3:8b（本机资源有限），SFT JSONL 保存在
  `workspace/lesson07/raft_dataset.jsonl`，可直接接入 LoRA/SFT 流程。

### Lesson 08：多表 SQL RAG

`metrics` + `method_families` 两表通过 `method` 关联，6 条问题覆盖 JOIN、过滤、
GROUP BY/AVG、排序、跨表条件：

| 策略 | 正确率 |
| ---- | ------ |
| Naive text RAG（两表行混合 BM25 top-3） | 0% |
| SQL RAG（多表 schema + 重试） | **100%** |

- 安全校验：`DROP`、多语句、`sqlite_master` 全被拒绝；
  只读连接 + SELECT-only + 表名白名单 + 自动 `LIMIT 20`；
- 1 条聚合查询首次生成 `m.metrics.MRR` 错误，第二次带错误反馈重试后成功；
- 暴露一个评测细节：只检查方法名时，模型多编了一个错误 MRR 也没被发现，
  把数值加入关键词后才发现并修正，说明答案评测要检查数值与约束。

### Lesson 09：代码调用图

对 `codebase/mini_rag` 建 AST 调用图（9 个符号、3 条边）：

```text
pipeline.Retriever.search -> bm25.BM25.top_k -> bm25.BM25.score
chunking.chunk_text -> chunking.split_sentences
```

7 条调用关系问题：

| 策略 | 正确率 | 平均上下文 |
| ---- | ------ | ---------- |
| Flat BM25 符号 top-3 | 57% | 956.1 字符 |
| 调用图扩展（caller/callee + 2 跳下游） | **100%** | 1383.7 字符 |

- Flat BM25 会把 `Retriever.search` 依赖的 `top_k` 误答成 `score`
  （因为 `score` 出现在检索结果里），也会把间接调用答成“不知道”；
- 调用图把边显式放进上下文后，直接/反向/2 跳调用都能答对；
- 代价是上下文变长约 45%，且 AST 静态分析无法覆盖动态分发、别名、反射和跨语言调用。

## 运行

```bash
cd courses/11-domain-rag-capstone
uv run python 01_code_rag.py
uv run python 02_table_rag.py
uv run python 03_multimodal_caption_rag.py
uv run python 04_pipeline_contract.py
uv run python 05_capstone.py
uv run python 07_raft.py
uv run python 08_multitable_sql.py
uv run python 09_code_call_graph.py
```

## 课程进度

| # | 状态 |
| - | ---- |
| 01 代码 RAG | ✅ 可运行 |
| 02 表格 RAG | ✅ 可运行 |
| 03 多模态 caption/OCR | ✅ 可运行 |
| 04 管道契约 | ✅ 可运行 |
| 05 Capstone | ✅ 可运行 |
| 06 框架笔记 | ✅ 已完成 |
| 07 RAFT 数据与干扰实验 | ✅ 可运行 |
| 08 多表 SQL RAG | ✅ 可运行 |
| 09 代码调用图 | ✅ 可运行 |

## 每课要搞懂的问题

1. **代码 RAG**：为什么按符号切分比固定窗口好？跨文件引用怎么处理？
2. **表格 RAG**：什么时候用文本检索，什么时候必须用 SQL？
3. **多模态**：caption/OCR 方案和 CLIP/ColPali 各适合什么场景？
4. **管道契约**：Retriever/Generator 接口应该包含哪些字段和语义？
5. **框架选型**：什么情况下值得引入 LangChain/LlamaIndex，什么时候手写更稳？
6. **Capstone**：多源路由、统一引用、权限和失败回退怎么设计？
7. **RAFT**：RAFT 训练样本里为什么要放干扰文档和带引用的推理链？
   为什么只改 prompt 不能替代微调？引用正确率怎么评测？
8. **多表 SQL**：为什么多表 JOIN 需要把 schema 和关联键交给模型？
   SQL 执行失败为什么要带错误反馈重试？表名白名单防什么？
9. **调用图**：AST 调用图能回答哪些符号检索答不了的问题？
   它为什么会漏边？调用图扩展的上下文成本怎么控制？
