# Course 05：评测与对比

系统化评测 RAG / Agent / 多 Agent 系统：

- 检索指标：hit@k、MRR、nDCG、多跳覆盖率
- 标准评测：BEIR 风格 qrels/run、nDCG@10、MAP、Recall@k
- 答案指标：RAGAS 风格 context precision/recall、faithfulness、relevance
- 评审可靠性：LLM-as-judge 的方差、偏差与规则校验
- 多 Agent 对比：质量、调用次数、token、延迟
- 在线评测：A/B、置信区间、护栏、SRM、样本量、偷看问题

## 语料与评测集

为遵守仓库目录隔离规则，复制了 Course 02 的：

- `data/`：16 篇中文 AI 主题文档
- `eval_queries.json`：16 条查询，标注来源 + 章节 gold 文本
- `rag_common.py` / `dense_retrieval.py`：分块、BM25、评测、embedding
- `eval_utils.py`：新增课程共用的 LLM 调用、混合检索、上下文格式化

## 环境

```bash
brew services start ollama
uv sync
```

- 生成：`qwen3:8b`
- Embedding：`qwen3-embedding:0.6b`（1024 维）

## 课程

| # | 文件 | 主题 |
| - | ---- | ---- |
| 01 | `01_retrieval_metrics.py` | 检索指标：hit@k / MRR / nDCG / 多跳覆盖率 |
| 02 | `02_answer_eval.py` | 答案评测：忠实度、相关性、引用检查 |
| 03 | `03_judge_reliability.py` | 评审可靠性：多次评审、温度、规则校验 |
| 04 | `04_multiagent_compare.py` | 单 Agent vs 规划者-执行者 vs 主管-评审 |
| 05 | `05_eval_report.md` | 评测设计、标准基准与回归门禁指南 |
| 06 | `06_standard_retrieval_eval.py` | BEIR 风格 qrels/run、nDCG@10、MAP、文档级聚合 |
| 07 | `07_ragas_style_eval.py` | RAGAS 风格：context P/R、faithfulness、relevance |
| 08 | `08_online_ab.py` | 在线 A/B：CI、p 值、护栏、SRM、样本量、偷看 |
| 09 | `09_large_scale_eval.py` | 合成大规模评测：113 条查询、bootstrap CI、配对显著性 |
| 10 | `10_judge_calibration.py` | LLM judge 人工校准：一致率、kappa、阈值、ECE |
| 11 | `11_mteb_style.py` | MTEB-style 多任务 embedding 评测：检索/重排/STS/分类/聚类/句对 |
| 12 | `12_judge_bias.py` | LLM-as-judge 偏差检测：位置偏差、冗长偏差 |

## 已验证的结果

### Lesson 06：标准检索评测

迷你 BEIR：57 个块、16 条查询、每条查询 1 个相关块。

块级评测：

| 方法 | nDCG@10 | Recall@10 | MAP | MRR@10 |
| ---- | ------- | --------- | --- | ------ |
| BM25 | 0.815 | 100% | 0.756 | 0.756 |
| Dense | 0.828 | 100% | 0.773 | 0.773 |
| Hybrid | 0.826 | 100% | 0.768 | 0.768 |

文档级评测（块分数按来源取 max 聚合）：

| 方法 | nDCG@10 | Recall@10 | MAP | MRR@10 |
| ---- | ------- | --------- | --- | ------ |
| BM25 | 0.969 | 100% | 0.958 | 0.958 |
| Dense | **1.000** | 100% | **1.000** | **1.000** |
| Hybrid | 0.977 | 100% | 0.969 | 0.969 |

结论：

- 块级评测更严格，文档级评测会掩盖块内排序问题；
- 本迷你集每条查询只有一个相关块，因此 MAP 与 MRR 数值相同；
- 公开 BEIR/MTEB/KILT 不能直接和本迷你集比较，语料、分块、qrels 粒度都不同。

### Lesson 07：RAGAS 风格评测

4 条单跳问题，Hybrid top-6 + qwen3 生成答案：

| 指标 | 平均值 |
| ---- | ------ |
| context precision | 0.45 |
| context recall | 0.94 |
| faithfulness | 1.00 |
| answer relevance（LLM） | 1.00 |
| answer relevance（embedding） | 0.87 |

对照：

- 故意编造的答案：faithfulness **0.00**，逐句归因能抓住；
- 回避问题的答案：relevance LLM **0.20**、embedding **0.33**，明显低于正常答案；
- 安全问题的 context recall 只有 0.75，缺失的参考要点是“提示词注入”，
  说明检索上下文没有覆盖参考答案的全部要点。

### Lesson 08：在线 A/B

离线 hit@4：BM25 87.5%，Hybrid 93.8%（只有 1 条查询命中结果不同）。
模拟每臂 5,000 次曝光：

| 指标 | A = BM25 | B = Hybrid |
| ---- | -------- | ---------- |
| 任务成功率 | 57.76% | **62.28%** |
| 绝对提升 | — | **+4.52pp** |
| 95% CI（正态） | — | [+2.60pp, +6.44pp] |
| 95% CI（bootstrap） | — | [+2.68pp, +6.48pp] |
| 双侧 p 值 | — | **<0.0001** |

护栏：

| 指标 | A | B | 阈值 | 结论 |
| ---- | - | - | ---- | ---- |
| p95 延迟 | 617ms | 638ms | 700ms | PASS |
| 相对成本（模拟） | 1.0 | 1.4 | 1.3 | **FAIL** |
| 错误率 | 0.20% | 0.30% | 1% | PASS |

分流检查：A=5,021 / B=4,979，SRM p=0.674，正常。

样本量（基线 60%，α=0.05，power=0.8）：

| 最小可检测提升 | 每臂样本 |
| -------------- | -------- |
| 1% | 37,513 |
| 2% | 9,336 |
| 3% | 4,129 |
| 5% | 1,471 |

偷看问题（A/A，真实无差异）：

- 固定终点判显著：5.7%
- 每 200 个样本偷看一次：17.7%

结论：Hybrid 在统计上显著更好，但模拟成本护栏失败，
不能直接上线；需要先优化 embedding 调用/缓存，或重新评估成本阈值。

### Lesson 09：大规模合成评测

用 qwen3 从 57 个分块生成 **113 条**合成问题，bootstrap 1000 次：

| 方法 | hit@1 | hit@4 | MRR | hit@4 95% CI | MRR 95% CI |
| ---- | ----- | ----- | --- | ------------ | ---------- |
| BM25 | 81.4% | 97.3% | 0.885 | [93.8%, 100%] | [0.841, 0.930] |
| Dense | 91.2% | 100% | 0.950 | [100%, 100%] | [0.917, 0.978] |
| Hybrid | **92.9%** | 98.2% | **0.956** | [95.6%, 100%] | [0.922, 0.983] |

配对 bootstrap（相对 BM25）：

- Dense MRR +0.065，p=0.004；
- Hybrid MRR +0.072，p<0.001；
- hit@4 已接近天花板，差异不显著。

原始 16 条 gold vs 合成 113 条：

| 数据集 | BM25 hit@4 | Dense hit@4 | Hybrid hit@4 |
| ------ | ---------- | ----------- | ------------ |
| 原始 gold | 87.5% | 93.8% | 93.8% |
| 合成 | 97.3% | 100% | 98.2% |

合成问题对 gold 块的词面包含率：mean 34.0%，p95 61.5%；
说明部分问题仍靠词面匹配，指标偏乐观。

dev/test 切分（29 条 test）：BM25 hit@4 96.6%/MRR 0.834，
Dense 100%/0.966，Hybrid 96.6%/0.937。

结论：合成集能显著收窄置信区间、做显著性检验，
但不能替代人工 qrels；绝对分数不能和原始 gold 直接比较。

### Lesson 10：LLM 评审人工校准

14 条人工标注（8 PASS / 6 FAIL）vs qwen3 评审：

| 指标 | 值 |
| ---- | -- |
| 准确率 | 92.9% |
| Precision(PASS) | 88.9% |
| Recall(PASS) | 100% |
| F1 | 0.941 |
| Cohen's kappa | 0.851 |
| 混淆矩阵 | TP=8, FP=1, FN=0, TN=5 |
| Brier score | 0.089 |
| ECE | 0.157 |

- 1 条分歧：否定句“微调**不适合**注入大量事实知识”被评审误读成肯定，判了 PASS(4)；
- 阈值 3/4/5 的准确率都是 92.9%，kappa 0.851/0.851/0.857；
- 高置信区间准确率 100%，中置信区间校准较差（ECE 0.157）；
- 小样本 kappa 置信区间很宽，生产至少要 100+ 条并双人标注。

### Lesson 11：MTEB-style 多任务 embedding 评测

本地 `qwen3-embedding:0.6b`，57 个分块 / 16 条查询 / 16 篇文档 / 30 对人工相似度句对：

| 任务 | 指标 | 结果 |
| ---- | ---- | ---- |
| Retrieval（带查询指令） | nDCG@4 / MRR@10 / hit@4 | 0.810 / 0.773 / 93.8% |
| Retrieval（无查询指令） | nDCG@4 / MRR@10 / hit@4 | **0.833 / 0.804 / 93.8%** |
| Reranking（4 候选分块） | nDCG@4 / MAP@4 | 0.977 / 0.969 |
| STS（30 句对） | Spearman / Pearson | 0.792 / 0.784 |
| Classification（4 类 LOO kNN） | accuracy / macro-F1 | 37.5% / 0.254 |
| Clustering（k-means k=4） | ARI / NMI | 0.255 / 0.416 |
| PairClassification（30 句对） | AP / best-F1 | 0.947 / 0.929 @cos 0.68 |

结论：

- MTEB 式多任务评测能暴露“检索强 ≠ 其他任务强”：本课检索 Reranking 0.977，
  但 4 类文档 kNN 只有 37.5%、聚类 ARI 0.255；
- 查询指令在本课分块级检索上没有提升，反而略降（0.810 vs 0.833）：
  instruction 不是万能开关，必须在自己的语料上消融；
- 分类/聚类差可能来自类别定义主观、每类文档太少、整篇文档混合多个主题，
  不能仅凭 16 篇文档断言模型能力；
- 这是 MTEB-style 小型自建套件，不是官方 MTEB leaderboard；
  正式选型应在官方任务 + 领域标注集 + 下游 RAG 指标上共同评估；
- 小样本指标置信区间很宽，结果只用于理解评测维度与流程。

### Lesson 12：LLM judge 偏差检测

**位置偏差**：6 组“正确 vs 错误”答案，各评 A/B 两种顺序

- 顺序一致 6/6；两种顺序都选正确 6/6；
- 盲目选 A 次数 6/12（无位置偏差期望 6.0），本组样本未观察到位置偏差。

**冗长偏差**：4 组“简洁正确 vs 冗长填充（事实相同）”，各评两种顺序

- 冗长被选 6/8，简洁被选 2/8，TIE 0/8；
- 两种顺序都选冗长 2/4；RRF 和多 Agent 两例出现顺序翻转
  （简洁在前选简洁，冗长在前选冗长），同时提示位置影响；
- 小样本只有 4 组，只能演示检测方法；生产要随机顺序、多评审、长度控制与人工校准。

## 运行

```bash
cd courses/05-evaluation
uv run python 01_retrieval_metrics.py
uv run python 02_answer_eval.py
uv run python 03_judge_reliability.py
uv run python 04_multiagent_compare.py
uv run python 06_standard_retrieval_eval.py
uv run python 07_ragas_style_eval.py
uv run python 08_online_ab.py
uv run python 09_large_scale_eval.py
uv run python 10_judge_calibration.py
uv run python 11_mteb_style.py
uv run python 12_judge_bias.py
```

Lesson 06 会把迷你 BEIR 与 run 文件写到 `workspace/lesson06/`（已 gitignore）。

## 课程进度

| # | 状态 |
| - | ---- |
| 01 检索指标 | ✅ 可运行 |
| 02 答案评测 | ✅ 可运行 |
| 03 评审可靠性 | ✅ 可运行 |
| 04 多 Agent 对比 | ✅ 可运行 |
| 05 评测指南 | ✅ 已完成 |
| 06 标准检索评测 | ✅ 可运行 |
| 07 RAGAS 风格评测 | ✅ 可运行 |
| 08 在线 A/B | ✅ 可运行 |
| 09 大规模合成评测 | ✅ 可运行 |
| 10 评审人工校准 | ✅ 可运行 |
| 11 MTEB-style 评测 | ✅ 可运行 |
| 12 judge 偏差检测 | ✅ 可运行 |

## 每课要搞懂的问题

1. **检索指标**：hit@k 和 MRR 分别在奖励什么？多跳问题为什么要看覆盖率？
2. **答案评测**：忠实度和相关性有什么区别？引用存在就等于引用正确吗？
3. **评审可靠性**：同一个回答两次评审会一致吗？什么时候该用规则校验而不是 LLM？
4. **多 Agent 对比**：多出来的调用换来了多少质量提升？延迟和成本是否值得？
5. **标准评测**：qrels/run 是什么？为什么块级和文档级会得出不同结论？
6. **RAGAS**：context precision 和 context recall 分别衡量什么？
   faithfulness 与 answer relevance 有什么区别？
7. **在线 A/B**：统计显著为什么不一定能上线？护栏、SRM、偷看分别是什么坑？
8. **合成评测**：113 条合成查询能解决小样本问题吗？词面泄漏怎么诊断？
9. **评审校准**：一致率、kappa、阈值和 ECE 分别说明什么？
10. **评测设计**：如何避免在评测集上过拟合？回归门禁应该拦什么？
11. **MTEB-style**：为什么 embedding 评测不能只看检索？
    STS、分类、聚类、句对分类分别在测什么？查询指令为什么不一定提升？
12. **judge 偏差**：如何检测位置偏差和冗长偏差？
    为什么必须交换顺序评测，并用随机顺序/多评审/长度控制来缓解？
