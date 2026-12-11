# Course 05：评测与对比

系统化评测 RAG / Agent / 多 Agent 系统：

- 检索指标：hit@k、MRR、nDCG、多跳覆盖率
- 答案指标：忠实度、相关性、引用支持
- 评审可靠性：LLM-as-judge 的方差、偏差与规则校验
- 多 Agent 对比：质量、调用次数、token、延迟

## 语料与评测集

为遵守仓库目录隔离规则，复制了 Course 02 的：

- `data/`：16 篇中文 AI 主题文档
- `eval_queries.json`：16 条查询，标注来源 + 章节 gold 文本
- `rag_common.py` / `dense_retrieval.py`：分块、BM25、评测、embedding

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
| 05 | `05_eval_report.md` | 评测设计与回归门禁指南 |

## 运行

```bash
cd courses/05-evaluation
uv run python 01_retrieval_metrics.py
uv run python 02_answer_eval.py
uv run python 03_judge_reliability.py
uv run python 04_multiagent_compare.py
```

## 课程进度

| # | 状态 |
| - | ---- |
| 01 检索指标 | ✅ 可运行 |
| 02 答案评测 | ✅ 可运行 |
| 03 评审可靠性 | ✅ 可运行 |
| 04 多 Agent 对比 | ✅ 可运行 |
| 05 评测指南 | ✅ 已完成 |

## 每课要搞懂的问题

1. **检索指标**：hit@k 和 MRR 分别在奖励什么？多跳问题为什么要看覆盖率？
2. **答案评测**：忠实度和相关性有什么区别？引用存在就等于引用正确吗？
3. **评审可靠性**：同一个回答两次评审会一致吗？什么时候该用规则校验而不是 LLM？
4. **多 Agent 对比**：多出来的调用换来了多少质量提升？延迟和成本是否值得？
5. **评测设计**：如何避免在评测集上过拟合？回归门禁应该拦什么？
