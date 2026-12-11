# Course 02：从零手写 RAG

不依赖 LangChain 等框架，从零实现检索增强生成（RAG）：

**加载 → 分块 → 检索 → 拼上下文 → 生成 → 引用 → 评测**

## 技术栈

- Python 3.14（uv 管理）
- 生成模型：本地 Ollama `qwen3:8b`（复用 Course 01）
- 检索：手写 BM25（中文字符 bigram）+ numpy 向量索引
- Embedding：`qwen3-embedding:0.6b`（Qwen3-Embedding-0.6B Q8_0，ModelScope 下载后导入 Ollama，1024 维）
- 不使用任何 RAG / agent 框架

## 环境

```bash
brew services start ollama   # 通常已在运行
uv sync                      # 安装 Python 依赖
```

Embedding 模型（Demo 02/04 需要）：

```bash
curl -L -C - -o ~/Downloads/Qwen3-Embedding-0.6B-Q8_0.gguf \
  'https://modelscope.cn/models/Qwen/Qwen3-Embedding-0.6B-GGUF/resolve/master/Qwen3-Embedding-0.6B-Q8_0.gguf'
# 校验（应为下面的串）
shasum -a 256 ~/Downloads/Qwen3-Embedding-0.6B-Q8_0.gguf
# 06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439
ollama create qwen3-embedding:0.6b -f Modelfile.qwen3-embedding
```

## 语料与评测

- `data/`：16 篇中文 AI 主题文档，覆盖 Agent、工具、RAG、检索、评测、安全等
- `eval_queries.json`：标注了预期来源的查询集，用于后续 hit@k 评测

## Demo 进度

| # | 文件 | 主题 | 状态 |
| -- | ---- | ---- | ---- |
| 01 | `01_naive_rag_bm25.py` | 最小 RAG 闭环：分块 + 手写 BM25 + 引用 | ✅ 可运行 |
| 02 | `02_dense_search.py` | 向量检索：embedding + 余弦相似度 + numpy 索引 | ✅ 可运行 |
| 03 | `03_chunking_eval.py` | 分块策略实验与 hit@k 检索评测 | ✅ 可运行 |
| 04 | `04_hybrid_rerank.py` | 混合检索 + RRF + LLM rerank | ✅ 可运行 |
| 05 | `05_rag_agent.py` | 检索变成 agent 工具：自主查询与多跳 | ✅ 可运行 |
| 06 | `06_rag_eval.py` | 答案评测：忠实度、相关性、LLM-as-judge | ✅ 可运行 |

## 运行

```bash
cd courses/02-rag-from-scratch
uv run python 01_naive_rag_bm25.py
uv run python 01_naive_rag_bm25.py "BM25 里的 IDF 是什么意思？"
```

## 每节课要搞懂的问题

1. **naive-rag**：为什么先检索再生成？分块、Top-K、提示词模板分别影响什么？
2. **dense-search**：向量检索和 BM25 各自擅长什么？相似度怎么算？
3. **chunking-eval**：块大小和重叠如何影响 hit@k？怎么用数据选参数？
4. **hybrid-rerank**：RRF 为什么不需要对齐分数？重排的代价是什么？
5. **rag-agent**：让模型自己决定搜什么，和固定检索流程差在哪？
6. **rag-eval**：怎么判断答案是"检索错了"还是"生成错了"？
