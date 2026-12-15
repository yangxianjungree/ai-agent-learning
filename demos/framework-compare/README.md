# Demo：自写契约 vs LangChain vs LlamaIndex vs Haystack vs DSPy

同一套 57 个分块、同一个 BM25、同一个 `hit@4` 评测，
分别用五种方式接入 Retriever / 程序：

1. 自写 `CustomBM25Retriever.search()`
2. LangChain `BaseRetriever._get_relevant_documents()`
3. LlamaIndex `BaseRetriever._retrieve()`
4. Haystack `@component` + `run()`
5. DSPy `RetrieverModel` + `dspy.Retrieve` + `RAGModule`（DummyLM 离线验证契约）

目的不是比较检索质量（底层完全相同），而是比较：
适配代码量、依赖数量、调用延迟、抽象成本。

## 环境

```bash
brew services start ollama
uv sync
```

依赖：

- 自写部分：`openai`、`python-dotenv`、`numpy`（本地 embedding 用）
- 框架：`langchain-core`、`llama-index-core`、`haystack-ai`、`dspy`

## 运行

```bash
cd demos/framework-compare
uv run python compare.py
uv run python dspy_optimize.py
```

## 结果

环境：

- 分块：57
- 查询：16（Course 02 的 gold 集）
- 已安装依赖：**98** 个（四个框架 + 传递依赖）
- `langchain-core 1.9.4`、`llama-index-core 0.14.26`、
  `haystack-ai 3.6.0`、`dspy 3.5.0`

检索质量：

| 实现 | hit@4 | adapter 代码行 |
| ---- | ----- | -------------- |
| Custom | 100% | 16 |
| LangChain | 100% | 12 |
| LlamaIndex | 100% | 14 |
| Haystack | 100% | 12 |
| DSPy | 100% | 25 |

调用延迟（200 次循环，同一 BM25）：

| 实现 | 平均延迟 | 相对开销 |
| ---- | -------- | -------- |
| Custom | 0.038ms | 1.00× |
| LangChain | 0.046ms | 1.21× |
| LlamaIndex | 0.076ms | 2.00× |
| Haystack | 0.036ms | 0.96× |
| DSPy | 0.039ms | 1.04× |

同一查询 Top-1 五者一致：`01-what-is-ai-agent.md`。
DSPy 用 `DummyLM` 验证 `Retrieve -> Predict(RAGSignature) -> Prediction(answer)` 契约，
不比较真实 LLM 生成延迟。

## DSPy 真实优化器 demo（dspy_optimize.py）

用本地 `qwen3:8b`（Ollama OpenAI 兼容接口）做 6 工具、可多选的路由任务：

- Signature `RouteRequest(request, tools -> selected_tools)`；
- 训练集 16 条 + 留出测试集 8 条（含大量“一次请求需要多个工具”的样本）；
- metric：解析预测工具集合与 gold 集合完全一致；
- 对比 `dspy.Predict` zero-shot 与 `BootstrapFewShot` 优化。

结果：

| 程序 | 测试准确率 | 说明 |
| ---- | ---------- | ---- |
| Zero-shot `dspy.Predict` | **100%** | qwen3 已能处理单/多工具请求 |
| `BootstrapFewShot` | **100%** | 注入 4 个 labeled demos，无额外收益；teacher 未收集到 full traces（0 条） |

结论：DSPy workflow（Signature/Module/metric/optimizer）跑通，但本任务太简单，
zero-shot 已到天花板；要看到优化收益需要更难任务、更弱/更小模型、
更少工具描述或更严格输出契约。GEPA/MIPROv2 等更强优化器通常需要更多调用预算。

## 怎么解读

- **质量完全一致**：框架没有换检索算法，BM25 还是 BM25。
- **适配代码不一定更长**：框架的基类接管了回调、异步、序列化等，
  所以 adapter 行数甚至比自写少；成本转移到了依赖和运行时。
- **依赖成本很高**：98 个包 vs 自写最小依赖；升级、审计、镜像体积都会变重。
- **延迟有开销**：LangChain 约 +21%，LlamaIndex 约 +2×（本机小数据）。
- **DSPy 的抽象层不同**：Signature/Module 面向 LM 程序与优化器，检索只是
  `RetrieverModel` 返回带 `long_text` 的 passage；`compare.py` 用 DummyLM 验证契约，
  `dspy_optimize.py` 用本地 qwen3 实跑 BootstrapFewShot（本任务 zero-shot 100%，优化无增益）。
- **框架的价值在生态**：多模型、多向量库、文档加载器、trace、Agent、部署。
- **小管道手写更可控**：契约简单时，自写更容易调试、审计和裁剪。
- **不要只看 demo 行数**：要算依赖、升级、锁定、调试和团队熟悉度。

## 什么时候用框架

适合：

- 需要接多种模型/向量库/文档源；
- 需要现成的 trace、回调、缓存、Agent 编排；
- 团队希望统一抽象和部署方式。

适合手写：

- 检索/排序/权限/成本强定制；
- 依赖和攻击面要最小化；
- 安全边界复杂（ACL、注入、多租户）；
- 已经有稳定的内部契约。

折中：

- 领域层保留自己的 `Document / Retriever / Generator` 契约；
- 框架只作为适配器/连接器；
- 用评测集验证框架是否真的带来收益。
