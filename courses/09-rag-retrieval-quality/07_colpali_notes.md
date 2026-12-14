# Lesson 07（笔记）：视觉文档检索与 ColPali

> 本课不跑代码。ColPali 类模型需要视觉语言模型和 GPU，本地 qwen3:8b 无法直接替代。
> 这里把机制、适用场景、代价和评测讲清楚，作为 Course 09 的选型补充。

## 1. 它解决什么问题

传统 RAG 的文档入口是“解析成文本”：

```text
PDF -> 文本提取 / OCR -> 分块 -> 文本 embedding -> 检索 -> LLM
```

这条链路在版面复杂的文档上会丢信息：

- 表格的行列关系被拍平，数字错位；
- 图表、流程图、公式、页眉页脚、批注无法用文本表达；
- 扫描件 OCR 出错后，检索和回答都会错；
- 双栏、跨页表格、阅读顺序需要额外规则。

Course 09 Lesson 01 已经看到：纯文本可能“碰巧”包含数字，但表格结构已经丢了。
ColPali 的思路是**跳过文本化，直接把页面图像作为检索对象**。

## 2. 核心机制

ColPali = PaliGemma（视觉语言模型）+ ColBERT 式 late interaction。

```text
页面图像
  -> ViT 切成 patch
  -> PaliGemma 编码为 patch embeddings（多向量）
  -> 建立多向量索引

查询文本
  -> 查询 token embeddings
  -> 对每个查询 token，在页面 patch 上取最大相似度
  -> 求和得到页面分数（MaxSim）
```

形式化：

```text
score(query, page) = Σ_{q_i ∈ query tokens} max_{p_j ∈ page patches} sim(q_i, p_j)
```

这与 Lesson 05 的句级 MaxSim 是同一个思想，但 ColPali 是 **token/patch 级**，
并且视觉编码器与检索目标是端到端训练的。Lesson 05 的负结果也说明了：
只拿现成 bi-encoder 切句子做 max，不能替代真正的 late interaction 模型。

## 3. 与文本 RAG 的对比

| 维度 | 文本 RAG | ColPali / 视觉 RAG |
| ---- | -------- | ------------------ |
| 输入 | 解析后的文本 | 页面图像 |
| 版面/表格/图表 | 依赖解析质量 | 原样保留 |
| OCR | 需要，且会出错 | 不需要 |
| 检索粒度 | 分块 / 段落 | 页面 / patch |
| 引用 | 可精确到句子 | 通常到页面，可高亮 patch |
| 存储 | 每块一个向量 | 每页几十到几百个 patch 向量 |
| 延迟 | 低 | 高（多向量打分） |
| 可解释性 | 文本片段 | 页面区域 |
| 适用 | 纯文本、合同、代码 | 财报、论文、扫描件、图表、PPT |

## 4. 代表工作

- **ColPali**（2024）：PaliGemma + late interaction，页面级检索，端到端免 OCR。
- **ColQwen2 / ColQwen2.5**：把视觉编码器换成 Qwen2-VL，中文和多语言场景更友好。
- **M3DocRAG**：多页、多文档、多模态 RAG，支持跨页问题。
- **VisRAG**：先检索页面图像，再把图像交给 VLM 生成答案。
- **Docling / MinerU / Marker**：仍然走“解析成结构化文本”的路线，和 ColPali 是互补而非替代。

## 5. 什么时候值得上

适合：

- 财报、研报、论文、说明书、扫描合同、PPT；
- 表格和图表是答案主要来源；
- OCR 质量不稳定，或版面本身携带语义；
- 可以接受页面级引用和更高的存储/延迟。

不适合：

- 纯文本知识库，文本解析已经很干净；
- 需要句子级精确引用和细粒度权限；
- 单机/低预算服务，无法承担多向量索引和 VLM 推理；
- 文档更新非常频繁，重建多向量索引成本高。

## 6. 工程代价

1. **存储**：一页可能产生数百个 patch 向量，是单向量页表示的几十倍。
2. **延迟**：MaxSim 要对每个查询 token 扫描页面 patch，需要专用多向量索引
   （Vespa、Qdrant、Weaviate 等支持 multi-vector）。
3. **模型**：PaliGemma / Qwen2-VL 参数量在 3B 级别，本地需要 GPU；
   量化后仍比文本 embedding 重得多。
4. **更新**：页面变化要重算整页 patch；增量索引比文本分块更粗。
5. **评测**：页级 recall@k 不等于端到端答对率，需要结合 VLM 生成评测。

## 7. 评测怎么做

- **检索层**：page recall@k、nDCG@k、MRR；按文档类型/版面类型分层。
- **答案层**：给定 top-k 页面，VLM 回答的准确率、引用正确率、拒答率。
- **效率**：索引大小、查询延迟、每页 patch 数、GPU 显存。
- **对照**：文本 RAG（Lesson 01 的解析 + Lesson 02 的分块）作为 baseline；
  如果文本 baseline 已经很好，ColPali 的额外成本未必值得。

## 8. 最小伪代码

```python
# 离线：页面图像 -> 多向量
page_vectors = visual_encoder(page_images)  # [num_pages, num_patches, dim]

# 在线：查询 token -> 多向量
query_vectors = text_encoder(query_tokens)  # [num_tokens, dim]

# MaxSim
scores = []
for page in page_vectors:
    sim = query_vectors @ page.T            # [num_tokens, num_patches]
    scores.append(sim.max(axis=1).sum())    # 每个 query token 取最大，再求和
top_pages = argsort(scores)[-k:]
```

真实实现还需要：patch 池化、归一化、多向量索引、批量推理、量化、缓存。

## 9. 安全与合规

- 页面图像可能包含**视觉提示注入**（图中文字要求模型忽略指令），
  不能把检索到的页面内容当作可信指令；
- 权限要落在页面/文档级，检索前过滤 ACL，避免多租户越权；
- 删除文档时要同时删除其 patch 向量和缓存；
- 页面截图可能包含 PII，日志和 trace 中要脱敏。

## 10. 本课程的取舍

本地环境只有 qwen3:8b 和 qwen3-embedding:0.6b，没有视觉语言模型，
因此本课只做机制笔记，不强行用文本模型模拟视觉检索。
如果后续要动手，建议：

1. 用 ColQwen2.5-3B 或 ColPali 的量化版本，先在 100 页文档上做 page recall@5；
2. 与 Lesson 01/02 的文本 RAG baseline 对比；
3. 再决定是否值得承担多向量索引和 VLM 推理成本。
