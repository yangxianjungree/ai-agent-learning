# Demo：BEIR SciFact 上的真实 BM25 评测

前面课程的评测集都是自建的小语料。这个 demo 换成真实公开基准：

- **BEIR SciFact**：科学事实核查检索
- corpus：5,183 篇论文摘要
- queries：1,109 条
- qrels：train 809 条 / test 300 条
- 数据约 2.7MB，来自 BEIR 官方数据集

目标：用真实 `corpus.jsonl / queries.jsonl / qrels.tsv` 跑一遍
标准检索评测，而不是自己构造 qrels。

## 数据

```bash
cd demos/beir-bm25
# 可选：需要代理时
HTTPS_PROXY=http://127.0.0.1:7890 uv run python prepare_data.py
# 不需要代理
uv run python prepare_data.py
```

数据会解压到 `workspace/scifact/`（已 gitignore）：

```text
workspace/scifact/
├── corpus.jsonl
├── queries.jsonl
└── qrels/
    ├── train.tsv
    └── test.tsv
```

## 评测

```bash
uv run python evaluate.py
```

流程：

1. 英文分词：小写 + 去停用词，不做 stemming；
2. 在 train 的前 120 条查询上网格搜索 `k1/b`；
3. 用最佳配置在 test 300 条上报告指标；
4. 保存 TREC run 文件到 `workspace/run_scifact_bm25.trec`。

## 结果

train 子集网格：

| k1 | b | nDCG@10 | Recall@100 |
| -- | - | ------- | ---------- |
| 0.9 | 0.4 | 0.6173 | 0.9000 |
| 1.2 | 0.5 | **0.6218** | 0.9083 |
| 1.5 | 0.75 | 0.6085 | 0.9083 |

test 300 条：

| 指标 | 值 |
| ---- | -- |
| nDCG@10 | **0.6602** |
| Recall@100 | 0.8726 |
| MAP | 0.6249 |
| MRR@10 | 0.6289 |

评测耗时约 1.6s（纯 Python BM25）。

BEIR 论文中 SciFact 的 BM25 nDCG@10 约为 **0.665**，
本 demo 的 0.6602 已在同一量级；差异来自分词、停用词、
stemming、字段处理和 `k1/b` 选择。

## 解读

- **真实 qrels 的价值**：测试集有 300 条查询，不再是一条样本左右指标。
- **BM25 仍然很强**：在 SciFact 这种术语密集的科学检索上，
  简单 BM25 就能接近论文基线。
- **调参要分 train/test**：本 demo 只在 train 子集选 `k1/b`，test 只报告。
- **分词影响很大**：没有 stemming 仍能接近基线，但换数据集可能差很多。
- **run 文件可复现**：`run_scifact_bm25.trec` 可用 `trec_eval` 等工具复核。
- **下一步**：Dense/Hybrid 需要为 5,183 篇文档建向量；
  MTEB 则要覆盖更多任务和模型，成本更高。

## 环境

- Python 3.14
- 纯标准库（无第三方依赖）
- 可选 `HTTPS_PROXY` 仅用于下载数据

## 已知局限

- 只跑了 BM25，没有 Dense/Hybrid；
- 只用一个数据集（SciFact），不能代表所有领域；
- 没有 stemming / 字段权重 / RM3；
- qrels 是 BEIR 标准标注，但 SciFact 的查询分布偏科学事实核查。
