# Demo：BEIR SciFact 上的真实 BM25 / Dense / Hybrid 评测

前面课程的评测集都是自建的小语料。这个 demo 换成真实公开基准：

- **BEIR SciFact**：科学事实核查检索
- corpus：5,183 篇论文摘要
- queries：1,109 条
- qrels：train 809 条 / test 300 条
- 数据约 2.7MB，来自 BEIR 官方数据集

目标：用真实 `corpus.jsonl / queries.jsonl / qrels.tsv` 跑一遍
标准检索评测，而不是自己构造 qrels；再比较 BM25、Dense 和 Hybrid。

## 数据

```bash
cd demos/beir-bm25
uv sync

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
uv run python evaluate.py             # BM25
uv run python embed_scifact.py        # Dense 向量，首次较慢
uv run python evaluate_dense_hybrid.py
uv run python evaluate_bm25f_rm3.py    # 字段权重 + 查询扩展
uv run python llm_rerank.py            # 本地 qwen3 listwise rerank
uv run python learned_rerank.py        # 特征 + 逻辑回归 reranker
HF_ENDPOINT=https://hf-mirror.com uv run python cross_encoder_rerank.py  # 神经 reranker
uv run python lambdamart_rerank.py     # LightGBM LambdaMART
uv run python candidate_depth.py       # 候选深度 20/50/100
HF_ENDPOINT=https://hf-mirror.com uv run python neural_feature_rerank.py  # LambdaMART + MiniLM 特征（depth=20）
DEPTH=100 HF_ENDPOINT=https://hf-mirror.com uv run python neural_feature_rerank.py  # depth=100
```

流程：

1. BM25：英文分词（小写 + 去停用词，不做 stemming），
   在 train 前 120 条查询上网格搜索 `k1/b`，test 300 条报告；
2. Dense：`qwen3-embedding:0.6b`，用 Ollama `/api/embed` 批量编码
   5,183 篇文档和 1,109 条查询，查询加英文 retrieval instruction；
3. Hybrid：BM25 + Dense 的 RRF，权重只在 train 子集上选；
4. 保存 TREC run 文件到 `workspace/`。

首次 `embed_scifact.py` 在本机 Ollama 上约需十几分钟；
向量缓存约 25MB，后续直接加载。

## 结果

### BM25：train 子集网格

| k1 | b | nDCG@10 | Recall@100 |
| -- | - | ------- | ---------- |
| 0.9 | 0.4 | 0.6173 | 0.9000 |
| 1.2 | 0.5 | **0.6218** | 0.9083 |
| 1.5 | 0.75 | 0.6085 | 0.9083 |

### test 300 条

| 方法 | nDCG@10 | Recall@100 | MAP | MRR@10 |
| ---- | ------- | ---------- | --- | ------ |
| BM25 | 0.6602 | 0.8726 | 0.6250 | 0.6289 |
| Dense（qwen3-embedding:0.6b） | 0.7062 | 0.9433 | 0.6619 | 0.6687 |
| **Hybrid（RRF）** | **0.7200** | **0.9567** | **0.6792** | **0.6835** |

Hybrid 的 train 子集权重搜索：

| BM25 权重 | Dense 权重 | nDCG@10 |
| --------- | ---------- | ------- |
| 1.0 | 1.0 | 0.6932 |
| 2.0 | 1.0 | 0.6849 |
| 1.0 | 2.0 | **0.7095** |
| 1.5 | 1.0 | 0.6972 |

最佳：**BM25×1.0 + Dense×2.0**。

### BM25F + RM3

字段权重（title×text）和 RM3 查询扩展，参数只在 train 子集上选：

| 方法 | nDCG@10 | Recall@100 | MAP | MRR@10 |
| ---- | ------- | ---------- | --- | ------ |
| BM25 | 0.6602 | 0.8726 | 0.6250 | 0.6289 |
| BM25F（title×1） | 0.6619 | 0.8726 | 0.6274 | 0.6310 |
| BM25 + RM3 | 0.6667 | 0.8882 | 0.6271 | 0.6297 |
| **BM25F + RM3** | **0.6728** | **0.8882** | **0.6328** | **0.6363** |

- BM25F 最佳 title 权重是 **1.0**，说明 SciFact 上 title 不需要额外加权；
- RM3 最佳参数：feedback docs=10、terms=10、alpha=0.5；
- 经典 IR 增强把 BM25 从 0.6602 提到 0.6728（+1.3pp），
  但仍低于 Dense（0.7062）和 Hybrid（0.7200）。

### LLM rerank

用本地 qwen3 对 Hybrid top-10 做 listwise 重排，前 40 条 test 查询：

| 方案 | nDCG@10 | MRR@10 |
| ---- | ------- | ------ |
| Hybrid | 0.7078 | 0.6575 |
| Hybrid + qwen3 rerank | 0.7063 | 0.6576 |

- nDCG@10 差值 **-0.0015**，基本没有增益；
- 40 条查询约 250s，单条约 6.3s，成本远高于收益；
- 原因：qwen3 不是专门的 cross-encoder reranker，listwise 排序也没有在
  SciFact 上训练/调 prompt；Hybrid top-10 已经很强。
- 结论：LLM rerank 不是免费午餐；生产应优先考虑训练好的
  cross-encoder，或只对 top-20 做轻量重排。

### Learned reranker（feature-based LTR）

用 Hybrid top-20 候选 + 9 个特征训练 pointwise 逻辑回归：

- 特征：BM25 分数/排名、Dense 分数/排名、Hybrid 分数、
  title/text 词重叠、字段长度；
- train 809 条查询，647/162 切分选 L2，test 300 条只报告。

| 方案 | nDCG@10 | MRR@10 | Recall@10 |
| ---- | ------- | ------ | --------- |
| Hybrid top-10 | 0.7200 | 0.6835 | 0.8484 |
| **Learned rerank top-10** | **0.7315** | **0.6947** | **0.8626** |

- nDCG@10 **+1.15pp**，MRR **+1.12pp**，Recall@10 **+1.42pp**；
- 最佳 L2=0.01；训练样本 12,940，正例 5.1%；
- 特征权重最高的是 `dense_rr`、`bm25_rr`、`dense_score`，
  说明“排名 + 稠密分数”是主要信号；
- 训练/推理成本远低于 LLM rerank，且可解释。

### Neural cross-encoder rerank

用 `sentence-transformers` + torch（Apple MPS）对 Hybrid top-20 做重排：

| Reranker | nDCG@10 | MRR@10 | Recall@10 |
| -------- | ------- | ------ | --------- |
| Hybrid（无 rerank） | 0.7200 | 0.6835 | 0.8484 |
| MiniLM-L6（MS MARCO） | 0.7047 | 0.6702 | 0.8394 |
| **BGE-reranker-base** | **0.7212** | **0.6880** | **0.8494** |

- MiniLM 反而下降 **-1.53pp**：MS MARCO 网页段落与 SciFact 科学摘要分布不匹配；
- BGE-base 只提升 **+0.12pp**，MRR +0.45pp，基本在噪声边缘；
- 两者都明显低于 feature-based learned reranker 的 **0.7315**；
- BGE 在 MPS 上跑 300×20 对需要数分钟，推理成本不低。

结论：**“神经 reranker”不等于“更好”**。模型领域匹配、候选深度、
训练数据比“有没有 cross-encoder”更重要。

### LightGBM LambdaMART

复用同样的 Hybrid top-20 候选和 9 个特征，把逻辑回归换成 LambdaMART：

| 方案 | nDCG@10 | MRR@10 | Recall@10 |
| ---- | ------- | ------ | --------- |
| Hybrid top-10 | 0.7200 | 0.6835 | 0.8484 |
| Learned logistic（上节） | 0.7315 | 0.6947 | 0.8626 |
| **LambdaMART top-10** | **0.7485** | **0.7169** | **0.8669** |

- train 647 / validation 162 / test 300；
- 训练样本 12,940，正例 5.1%；
- early stopping 最佳迭代 72；
- validation：Hybrid 0.7253 → LambdaMART **0.8521**；
- **test 0.7485**，比 Hybrid **+2.85pp**，比逻辑回归 **+1.70pp**。

特征重要性（gain）最高：`hybrid_norm`、`dense_rr`、`bm25_norm`、
`log_text_len`、`dense_score`。

注意 validation 0.8521 远高于 test 0.7485：早期停止/选参在 validation 上会乐观，
且 train/validation 与 test 的查询分布有差异；**以 test 数字为准**。

### 候选深度实验

同一套 LambdaMART 与特征，只改变候选池深度（Hybrid top-N）：

| 深度 | 训练样本 | 最佳迭代 | val nDCG@10 | test nDCG@10 | MRR@10 | Recall@10 |
| ---- | -------- | -------- | ----------- | ------------ | ------ | --------- |
| 20 | 12,940 | 72 | **0.8521** | 0.7485 | 0.7169 | 0.8669 |
| 50 | 32,350 | 92 | 0.7869 | 0.7540 | 0.7210 | 0.8752 |
| 100 | 64,700 | 94 | 0.7745 | **0.7566** | 0.7209 | **0.8886** |

- 深度越大，相关文档越可能进入候选池，test nDCG@10 和 Recall@10 上升；
- 但按 validation 选深度会选 **20**，按 test 观察最佳是 **100**：
  validation 与 test 出现反转，说明验证集选参不可靠；
- test 数字只用于报告，不能拿 test 调深度；
- 深度 100 比 Hybrid 高 **+3.66pp**，但训练样本和 rerank 成本是 20 的 5 倍；
- 生产应用交叉验证/独立验证选深度，并按延迟预算做两阶段召回。

### LambdaMART + MiniLM 特征

把 MiniLM cross-encoder 分数作为第 10 个特征，分别试 depth=20 和 depth=100：

| 方案 | nDCG@10 | MRR@10 | Recall@10 |
| ---- | ------- | ------ | --------- |
| Hybrid top-10 | 0.7200 | 0.6835 | 0.8484 |
| LambdaMART（9 特征，depth=20） | 0.7485 | 0.7169 | 0.8669 |
| LambdaMART + MiniLM（depth=20） | **0.7528** | **0.7259** | 0.8592 |
| LambdaMART（9 特征，depth=100） | **0.7566** | 0.7209 | **0.8886** |
| LambdaMART + MiniLM（depth=100） | 0.7562 | 0.7215 | 0.8869 |

- depth=20：MiniLM 特征带来 **+0.43pp** nDCG、+0.90pp MRR；
- depth=100：MiniLM 特征 **-0.04pp**，基本无增益；
- `minilm_score` 在 depth=100 特征重要性中排第 6（gain 1522.8），
  但候选池已经足够深，MiniLM 信号与 Hybrid/Dense 排名高度重叠；
- depth=20 打分 22,180 对，depth=100 打分 110,900 对，成本 5 倍；
- 结论：神经特征在浅候选池更有价值；深候选池下收益递减。

## 解读

- **Dense 明显强于 BM25**：nDCG@10 从 0.6602 提到 0.7062（+4.6pp）；
- **Hybrid 再提升**：0.7200（比 BM25 +6.0pp，比 Dense +1.4pp）；
- **本地 0.6B embedding 已经够用**：不需要云 API；
- **权重有影响**：Dense 权重 2.0 比 1:1 更好，但只在 train 子集上选；
- **真实 qrels 的价值**：300 条 test 查询，指标比 16 条小样本稳定得多；
- **和 BEIR 论文比要看设置**：分词、stemming、字段权重、embedding 模型都不同，
  不能只看一个数字。

BEIR 论文 SciFact BM25 nDCG@10 约 **0.665**，本 demo 的 0.6602 已在同一量级。

## 环境

- Python 3.14
- `numpy`、`torch`、`sentence-transformers`、`lightgbm`
- 本地 Ollama + `qwen3-embedding:0.6b`
- 可选 `HF_ENDPOINT=https://hf-mirror.com` 下载 reranker
- 可选 `HTTPS_PROXY` 仅用于下载数据

## 已知局限

- 只跑了一个数据集（SciFact），不能代表所有领域；
- Dense 只用了一个 0.6B 模型，没有对比更大模型；
- 没有 SPLADE、更大 embedding 模型；
- Learned reranker / LambdaMART 只用 Hybrid 候选和 9 个手工特征，
  上限受候选生成和特征质量限制；
- 候选深度实验里 validation 选 20、test 观察 100，验证集选参存在分布差异；
- MiniLM 特征在 depth=20 有 +0.43pp，depth=100 无增益（-0.04pp）；
- Cross-encoder 只试了 MiniLM/BGE-base 两个模型，没有领域微调；
- LLM rerank 只跑了 40 条查询，未做 prompt/模型调优；
- BM25 没有 stemming，Dense 没有做文档/查询对称性调优；
- qrels 是 BEIR 标准标注，但 SciFact 偏科学事实核查。
