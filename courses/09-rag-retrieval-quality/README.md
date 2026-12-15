# Course 09：RAG 数据与检索质量

真实 RAG 的第一瓶颈通常不是 embedding 不够强，而是：

- 文档没有正确解析（PDF 版面、表格、扫描件）
- 分块切坏了（脱离上下文、粒度不合适）
- 排序与过滤不够（rerank、MMR、metadata）
- 索引没有选对（暴力检索、IVF、PQ、HNSW）

本课程在本地 qwen3:8b + qwen3-embedding:0.6b 上逐项做可运行实验，
所有指标都在同一套 16 篇 Markdown 语料和 16 条 gold 查询上对比。

## 课程

| # | 文件 | 主题 | 状态 |
| - | ---- | ---- | ---- |
| 01 | `01_pdf_layout.py` | PDF/表格解析：纯文本 vs 版面感知 | ✅ 可运行 |
| 02 | `02_advanced_chunking.py` | Parent-child、Contextual Retrieval | ✅ 可运行 |
| 03 | `03_raptor.py` | RAPTOR：层级聚类 + 递归摘要 + 跨层检索 | ✅ 可运行 |
| 04 | `04_rerank_mmr.py` | LLM rerank、MMR、self-query | ✅ 可运行 |
| 05 | `05_sparse_late.py` | SPLADE-lite、句级 MaxSim（轻量实验） | ✅ 可运行 |
| 06 | `06_vector_index.py` | 暴力检索 vs IVF/PQ，recall/latency/内存 | ✅ 可运行 |
| 07 | `07_colpali_notes.md` | 视觉文档检索（ColPali）概念与选型 | ✅ 笔记 |
| 08 | `08_hnsw_faiss.py` | FAISS Flat / IVF / PQ / HNSW 实测 | ✅ 可运行 |
| 09 | `09_ocr_scanned.py` + `vision_ocr.swift` | 扫描件/图片 OCR（macOS Vision）：清晰/旋转/低清对比 | ✅ 可运行 |
| 10 | `10_parse_tools_notes.md` | Docling / MinerU / Marker 等解析工具选型笔记 | ✅ 笔记 |
| 11 | `11_semantic_chunking.py` | 语义分块：句子 embedding 断点 vs fixed-size 对照 | ✅ 可运行 |
| 12 | `12_llm_contextual_chunking.py` | LLM 生成版 Contextual Retrieval（缓存 57 个分块说明） | ✅ 可运行 |

## 已验证的结果

### Lesson 01：PDF 解析

合成 PDF 包含标题、段落、表格：

- PyMuPDF 纯文本：能读到部分数字，但表格行列关系丢失；
- `pymupdf4llm`：保留 Markdown 标题与表格；
- `pdfplumber`：正确提取表格行；
- 按字号识别标题：`方法对比`、`结论`、`更新策略` 全部识别。

### Lesson 02：进阶分块

| 策略 | 块数 | BM25 hit@4 | BM25 MRR | Dense hit@4 | Dense MRR |
| ---- | ---- | ---------- | -------- | ----------- | --------- |
| baseline | 57 | 87.5% | 0.756 | 93.8% | 0.773 |
| parent-child | 58 | 87.5% | 0.723 | 87.5% | 0.723 |
| contextual | 57 | **100%** | **0.812** | **100%** | **0.813** |

Contextual Retrieval 的轻量版（文档/章节前缀）提升明显；
parent-child 在这套语料上反而略降，说明分块策略没有绝对最优。

### Lesson 03：RAPTOR

构建结果：57 个叶子 + 8 个 L1 摘要 + 3 个 L2 摘要 + 1 个根摘要 = 69 个节点，
共 12 次 LLM 摘要调用。

单跳 gold 查询：

| 模式 | hit@1 | hit@4 | MRR |
| ---- | ----- | ----- | --- |
| leaf-only | 62.5% | 93.8% | 0.773 |
| RAPTOR | 62.5% | 93.8% | 0.769 |

4 条主题型查询：

| 模式 | top-4 上下文单元覆盖率 | 6 叶子预算覆盖率 |
| ---- | ---------------------- | ---------------- |
| leaf-only | 25.8% | 43.3% |
| RAPTOR | **45.0%** | **45.0%** |

结论：

- RAPTOR 对单跳精确查询基本中性，摘要节点可能轻微挤占排名；
- 主题型查询的 top-4 来源覆盖明显提升，但聚类/摘要质量决定上限；
- 本课第二条主题查询（RAG 检索质量）两种模式都只覆盖 20%，
  说明多主题查询如果被拆到不同簇，RAPTOR 也救不了；
- 摘要构建成本是“聚类数 × LLM 调用”，叶子多时要考虑增量更新。

### Lesson 04：重排与上下文选择

**LLM rerank（dense top-8 交给 qwen3 重排）**

| 方案 | hit@1 | hit@4 | MRR |
| ---- | ----- | ----- | --- |
| dense | 62.5% | 93.8% | 0.773 |
| dense + rerank | **75.0%** | 93.8% | **0.840** |

平均延迟约 1.4s/query（模型已加载；首次运行约 4.8s），
16 条查询约 11.6k prompt tokens。

**MMR（dense top-20 中选 6 条）**

| 方案 | hit@4 | MRR | 来源多样性 | 平均相似度 |
| ---- | ----- | --- | ---------- | ---------- |
| dense top-6 | 93.8% | 0.766 | 54.2% | 0.519 |
| MMR λ=0.9 | 93.8% | 0.766 | 55.2% | 0.513 |
| MMR λ=0.7 | 87.5% | 0.747 | 61.5% | 0.481 |
| MMR λ=0.5 | 81.2% | 0.726 | **81.2%** | **0.409** |

λ 越小，多样性越高、相关性越低；MMR 适合“给模型看多篇材料”的场景。

**self-query（LLM 抽取 source / heading 过滤条件）**

| 方案 | hit@1 | hit@4 | MRR | source P@4 | 平均候选数 |
| ---- | ----- | ----- | --- | ---------- | ---------- |
| unfiltered | 50.0% | 100% | 0.688 | 68.8% | 57.0 |
| self-query | 50.0% | 100% | 0.688 | **100%** | **3.2** |

4 条查询中 3 条由 LLM 正确抽出 source，1 条（本地模型量化）由词面兜底。
过滤后 hit@k 没有变化（本来就能召回），但候选集从 57 降到 3.2，
source P@4 从 68.8% 提升到 100%，对上下文纯度和后续 rerank 成本都有价值。

### Lesson 05：稀疏检索与后期交互

**SPLADE-lite：LLM 关键词扩展 + BM25**

| 方案 | hit@1 | hit@4 | MRR |
| ---- | ----- | ----- | --- |
| BM25 | 62.5% | 87.5% | 0.756 |
| BM25 + 文档扩展 | 68.8% | 87.5% | 0.791 |
| BM25 + 查询扩展 | 68.8% | **93.8%** | **0.795** |
| BM25 + 两者 | 68.8% | 87.5% | 0.789 |

文档扩展和查询扩展各自都能提升 BM25；两者同时开启没有叠加，
说明扩展词会引入噪声，扩展不是越多越好。

**句级 MaxSim vs 整块 dense**

| 方案 | hit@1 | hit@4 | MRR |
| ---- | ----- | ----- | --- |
| Dense 整块 | 62.5% | 93.8% | 0.773 |
| 句级 MaxSim 独立 | 31.2% | 75.0% | 0.536 |
| Dense + MaxSim α=0.05 | 62.5% | 93.8% | 0.772 |
| Dense + MaxSim α=0.1 | 56.2% | 93.8% | 0.741 |
| Dense + MaxSim α=0.2 | 56.2% | 87.5% | 0.727 |
| MaxSim rerank top-20 | 31.2% | 75.0% | 0.537 |

这是一个负结果：把句子切开再取 max，不能复现 ColBERT。
真正的 ColBERT 依赖 token 级表示和端到端训练；
SPLADE-lite 也只是“LLM 扩展 + BM25”的近似，不是真正的 SPLADE 模型。

### Lesson 06：向量索引

数据：20,000 条 128 维合成向量（2,000 个真实簇，平均每簇 10 条），200 条查询。
IVF：nlist=64；PQ：m=16、ksub=256，内存 0.43MB，压缩 22.7×。

| 方案 | recall@10 | 延迟/查询 | 内存 |
| ---- | --------- | --------- | ---- |
| 暴力检索 | 100% | 0.18ms | 9.8MB |
| IVF nprobe=1 | 70.3% | 0.03ms | 9.8MB |
| IVF nprobe=4 | 87.1% | 0.10ms | 9.8MB |
| IVF nprobe=8 | 92.7% | 0.17ms | 9.8MB |
| IVF nprobe=16 | 96.6% | 0.39ms | 9.8MB |
| PQ m=16 | 84.9% | 2.42ms | **0.43MB** |
| IVF(4) + PQ | 78.9% | 0.19ms | **0.43MB** |
| IVF(8) + PQ | 82.3% | 0.34ms | **0.43MB** |

结论：

- IVF 用 nprobe 控制 recall/延迟权衡；
- PQ 大幅压缩内存，但会损失精度，且 numpy 实现的 ADC 不一定更快；
- IVF+PQ 先用粗聚类缩小候选，再用 PQ 打分，是常见组合；
- 合成数据每簇约 10 条，recall@10 更接近“是否找对簇”；
  真实数据要结合 recall@k 与端到端任务评测；
- 绝对值不代表 FAISS/HNSWlib/ScaNN；生产应使用优化实现。

### Lesson 08：FAISS Flat / IVF / PQ / HNSW

同一份 20,000 × 128 数据：

| 方案 | recall@10 | 延迟/查询 | 构建时间 | 索引大小 |
| ---- | --------- | --------- | -------- | -------- |
| Flat（暴力） | 100% | 0.144ms | 0.00s | 9.77MB |
| IVF nprobe=1 | 77.7% | 0.005ms | 0.02s | 9.95MB |
| IVF nprobe=4 | 92.5% | 0.018ms | 0.02s | 9.95MB |
| IVF nprobe=8 | 95.5% | 0.025ms | 0.02s | 9.95MB |
| IVF nprobe=16 | 97.6% | 0.043ms | 0.02s | 9.95MB |
| PQ m=16 nbits=8 | 85.8% | 0.069ms | 0.91s | **0.43MB** |
| HNSW efSearch=16 | 99.4% | 0.013ms | 2.59s | 14.96MB |
| HNSW efSearch=64 | **100%** | 0.046ms | 2.59s | 14.96MB |
| HNSW efSearch=128 | 100% | 0.089ms | 2.59s | 14.96MB |

结论：

- Flat 精确但 O(N) 扫描；IVF 用 nprobe 换延迟；
- PQ 内存降 22×，精度损失约 14pp；
- HNSW 在 efSearch=16 就有 99.4% 召回，延迟 0.013ms，但索引更大、构建更慢；
- 生产按规模、内存、SLA 和更新频率选索引。

### Lesson 09：扫描件 OCR（macOS Vision）

合成一页带标题、中文段落和表格的报告，渲染为图片：

- 原始 PDF 文本层 220 字符；图片型扫描 PDF 文本层 **0 字符**
  → 普通 text 提取拿不到内容，必须先渲染再 OCR；
- Swift 调用 macOS Vision OCR（`zh-Hans` + `en-US`），输出行文本、置信度、bbox。

| 变体 | 行数 | 字符 | 平均置信度 | 关键词召回 |
| ---- | ---- | ---- | ---------- | ---------- |
| clean 2x | 18 | 214 | 68.3% | **100%** |
| rotated 3° | 18 | 212 | 59.4% | 90% |
| lowres 0.55x + blur | 18 | 209 | 44.4% | 80% |

- 清晰扫描件标题、正文、表格数字全部识别；
- 旋转 3° 把 `Hybrid` 识别成 `Hyprid`、`0.773` 识别成 `0.713`；
- 低分辨率 + 模糊出现 `Hyorid`、`content_hash`→`contert hath`、
  `Q.773` 等错误，关键词召回降到 80%；
- OCR 输出是“按行文本”，表格行列结构丢失，需要版面/表格结构识别；
- 保留 bbox 与置信度可用于低置信度人工复核与引用定位。

### Lesson 10：解析工具笔记

- 梳理“文本层检查 → OCR → 版面分析 → 表格结构 → 结构化输出”流水线；
- 对比 PyMuPDF、pdfplumber、pymupdf4llm、Tesseract、PaddleOCR、
  Docling、MinerU、Marker、Unstructured 的强项与代价；
- 未强行安装重型工具的原因：模型/磁盘/下载成本高，且本课已用小实验覆盖关键链路。

### Lesson 11：语义分块

152 个句子，相邻句子 cosine 中位数约 0.54；
参数 `threshold=0.55, min_chars=100, max_chars=300`：

| 策略 | 块数 | 平均长度 | BM25 hit@4 | BM25 MRR | Dense hit@4 | Dense MRR |
| ---- | ---- | -------- | ---------- | -------- | ----------- | --------- |
| baseline | 57 | 87 | 87.5% | 0.756 | 93.8% | 0.773 |
| fixed-300 对照 | 19 | 247 | 93.8% | **0.884** | 100% | **0.938** |
| semantic（23 语义断点） | 39 | 124 | 93.8% | 0.773 | 100% | 0.807 |

结论：

- 语义分块比 baseline 有提升（Dense MRR 0.773→0.807），但**同长度对照 fixed-300
  提升更大**（0.938）：本课收益主要来自“合并成更大的块”，不是语义边界本身；
- 语义分块需要额外编码每个句子（152 次 embedding）并维护句子向量缓存；
- 阈值/min/max 对块数、块长和指标影响大；小语料下必须带 fixed-size 对照，
  否则容易把“块更大”误判为“语义分块更优”；
- Late Chunking 需要 token 级 embedding，Ollama 文本 embedding 接口无法直接复现。

### Lesson 12：LLM 生成版 Contextual Retrieval

用 qwen3:8b 为 57 个 baseline 分块逐个生成不超过 60 字的上下文说明（缓存），
再与 baseline、程序化标题前缀对比：

| 策略 | 块数 | 平均长度 | BM25 hit@4 | BM25 MRR | Dense hit@4 | Dense MRR |
| ---- | ---- | -------- | ---------- | -------- | ----------- | --------- |
| baseline | 57 | 87 | 87.5% | 0.756 | 93.8% | 0.773 |
| contextual-prog | 57 | 114 | 100% | 0.812 | 100% | 0.813 |
| contextual-llm | 57 | 149 | 100% | **0.833** | 100% | 0.802 |

结论：

- LLM 上下文比 baseline 明显提升，BM25 MRR 0.756→0.833；
- 程序化前缀同样达到 100% hit@4，且零 LLM 成本；LLM 说明只略优于 BM25 的 MRR，
  Dense MRR（0.802）甚至略低于程序化前缀（0.813）；
- 每个分块一次 LLM 调用 + 上下文变化后重建 embedding，成本高；
- 说明可能复述/带噪声，生产要按分块哈希缓存、限长、抽检，并按评测决定是否值得。

### Lesson 07：ColPali 笔记

- 机制：页面图像 → ViT patch → 视觉语言模型 → 多向量；
  查询 token 与页面 patch 做 MaxSim；
- 优点：免 OCR、保留版面/表格/图表，页面级引用；
- 代价：多向量存储、MaxSim 延迟、VLM 推理成本、更新粒度粗；
- 适用：财报、论文、扫描件、PPT；不适用纯文本、低预算、句子级引用场景；
- 本课只做笔记，不强行用文本模型模拟视觉检索。

## 环境

```bash
brew services start ollama
uv sync
```

- 生成：`qwen3:8b`
- Embedding：`qwen3-embedding:0.6b`
- PDF：PyMuPDF、pdfplumber、pymupdf4llm、reportlab
- 数值：numpy、faiss-cpu、pillow
- OCR：macOS 内置 Vision（Swift 脚本调用），无需 tesseract / 云端

## 语料

- `data/`：16 篇 Markdown 语料（从 Course 02 复制）
- Lesson 01 会在 `workspace/` 下生成合成 PDF
- `workspace/`、`index/` 已 gitignore；删除 `index/` 会自动重建
- RAPTOR 树、文档/查询扩展、句级向量都会缓存在 `index/`

## 运行

```bash
cd courses/09-rag-retrieval-quality
uv run python 01_pdf_layout.py
uv run python 02_advanced_chunking.py
uv run python 03_raptor.py
uv run python 04_rerank_mmr.py
uv run python 05_sparse_late.py
uv run python 06_vector_index.py
uv run python 08_hnsw_faiss.py
uv run python 09_ocr_scanned.py
uv run python 11_semantic_chunking.py
uv run python 12_llm_contextual_chunking.py
```

首次运行 03/05 会多次调用 qwen3 生成摘要/关键词，耗时较长；
之后会加载 `index/` 缓存。

## 关键结论

1. **先修数据，再换模型**：解析和分块对召回的影响，往往大于换 embedding。
2. **Contextual Retrieval 性价比高**：程序化文档/章节前缀就能显著提升。
3. **RAPTOR 不是万能**：单跳基本中性，主题型查询才可能受益，且依赖聚类质量。
4. **rerank 提升精度，MMR 提升多样性**：两者目标不同，要分别评测。
5. **self-query 的价值在约束**：候选集和权限范围缩小，source 纯度提升。
6. **扩展有噪声**：文档/查询扩展各自有效，但不保证可叠加。
7. **late interaction 不能随便近似**：句级 MaxSim 明显不如整块 dense，
   真正的 ColBERT 需要 token 级训练。
8. **索引是取舍**：IVF 用 recall 换延迟，PQ 用精度换内存；
   HNSW 用图结构换更高的 recall-latency，但内存和构建成本更高；
   先明确 SLA，再选 nprobe / 码字数量 / HNSW 参数。

## 每课要搞懂的问题

1. **PDF 解析**：为什么表格行列关系会丢？版面感知解析多了什么信息？
2. **进阶分块**：Parent-child 和 Contextual Retrieval 各自解决什么问题？
3. **RAPTOR**：层级摘要适合什么类型的问题？构建成本是多少？
4. **重排**：cross-encoder 和 bi-encoder 的本质区别是什么？MMR 解决什么？
5. **稀疏/后期交互**：SPLADE 与 ColBERT 各在哪个环节做文章？
   为什么本课的句级 MaxSim 近似失败？
6. **向量索引**：IVF/PQ 用精度换什么？HNSW 适合什么规模？
   FAISS 的 Flat/IVF/PQ/HNSW 实测差异有多大？
7. **视觉检索**：ColPali 什么时候值得上？它的存储和延迟代价是什么？
8. **扫描件 OCR**：为什么图片型 PDF 的文本提取为空？
   旋转/模糊会怎样影响 OCR 置信度与关键词召回？
   为什么 OCR 文本不能直接恢复表格结构？
9. **语义分块**：句子相似度断点解决了什么问题？为什么必须加固定长度对照？
   Late Chunking 为什么需要 token 级 embedding？
10. **LLM Contextual Retrieval**：LLM 生成的上下文比程序化前缀多带来什么？
    为什么每个分块调用 LLM 前要先算成本收益？
