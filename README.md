# AI Agent 学习

AI Agent 开发学习仓库。每个课程 / demo 位于独立子目录，互不影响；仓库规则见 [CLAUDE.md](CLAUDE.md)。

## 课程（courses/）

系统性课程，按学习顺序编号。

| 编号 | 目录 | 主题 | 状态 | 备注 |
| ---- | ---- | ---- | ---- | ---- |
| 01 | [courses/01-agent-from-scratch](courses/01-agent-from-scratch/) | 从零手写 Agent：最简调用 → 工具调用 → agent loop → 记忆 → 迷你 agent | 5/5 demo 可运行 | 本地 Ollama qwen3:8b；含 HTML 教学图解 `architecture.html` |
| 02 | [courses/02-rag-from-scratch](courses/02-rag-from-scratch/) | 从零手写 RAG：BM25 → 向量检索 → 分块评测 → 混合重排 → Agentic RAG → 答案评测 | 6/6 demo 可运行 | 复用 qwen3:8b + qwen3-embedding:0.6b |
| 03 | [courses/03-rag-evolution](courses/03-rag-evolution/) | RAG 演进史：Naive → Advanced → GraphRAG → 本体/AutoRAG/Agentic → LLM Wiki → SAG2-lite → HippoRAG/LightRAG-lite | 9/9 课可运行 + 时间线 | 复用 qwen3:8b + qwen3-embedding:0.6b |
| 04 | [courses/04-mcp-multi-agent](courses/04-mcp-multi-agent/) | MCP 与多 Agent：手写 MCP 子集 → tools/resources/prompts → 规划者-执行者 → 主管-评审 → 工具检索与并行 DAG → 官方 MCP SDK 2.x → streamable HTTP | 7/7 课可运行 | 复用 qwen3:8b + mcp 2.3.0；HTTP 本地端口 :8013 |
| 05 | [courses/05-evaluation](courses/05-evaluation/) | 评测与对比：检索指标 → 答案评测 → 评审可靠性 → 多 Agent 对比 → BEIR/RAGAS → 在线 A/B → 合成大规模评测 → judge 人工校准 → MTEB-style 多任务 embedding 评测 → judge 偏差检测 | 11/11 课可运行 + 指南 | 复用 qwen3:8b + qwen3-embedding:0.6b |
| 06 | [courses/06-production](courses/06-production/) | 生产化与可观测性：追踪 → 成本/延迟 → 回归门禁 → 故障注入 → HTTP 服务 | 5/5 课可运行 | 复用 qwen3:8b + FastAPI |
| 07 | [courses/07-incremental-rag](courses/07-incremental-rag/) | 增量索引与知识更新：变更检测 → 增量构建 → CRUD 测试 → 蓝绿切换 → 代码符号 | 5/5 课可运行 | 复用 qwen3-embedding:0.6b |
| 08 | [courses/08-self-evolving-agents](courses/08-self-evolving-agents/) | 自进化 Agent 与 RSI：版本化产物 → harness 变异 → 本体演化 → LLM 提案变异 → 评测门禁与回滚 | 5/5 课可运行 + 守则 | 复用 qwen3-embedding:0.6b / qwen3:8b |
| 09 | [courses/09-rag-retrieval-quality](courses/09-rag-retrieval-quality/) | RAG 数据与检索质量：PDF/表格解析 → 扫描件 OCR → 进阶分块/语义分块 → LLM Contextual Retrieval → RAPTOR → 重排/MMR → 稀疏/后期交互 → 向量索引 → FAISS HNSW → 解析工具笔记 | 10/10 课可运行 + 2 篇笔记 | PDF 工具 + macOS Vision OCR + qwen3 模型 + numpy + faiss-cpu |
| 10 | [courses/10-adaptive-rag-reliability](courses/10-adaptive-rag-reliability/) | 自适应 RAG 与安全：查询路由 → 分解 → Self-RAG/CRAG → 对话记忆 → 上下文压缩 → 注入/ACL → Adaptive-RAG → 投毒/PII/删除 → step-back/RAG-Fusion → IRCoT/FLARE → 长期记忆 → 长上下文 → 训练分类器 → MemGPT 分层记忆 → 主动学习 → 引用归因与 CoVe | 16/16 课可运行 + 清单 | 复用 qwen3:8b + qwen3-embedding:0.6b |
| 11 | [courses/11-domain-rag-capstone](courses/11-domain-rag-capstone/) | 领域 RAG 与 Capstone：代码符号/调用图 → 表格 SQL/多表 JOIN → 多模态 caption/OCR → 管道契约 → 多源助手 → RAFT 数据与干扰实验 | 8/8 课可运行 + 框架笔记 | 复用 qwen3:8b + qwen3-embedding:0.6b + sqlite3 |
| 12 | [courses/12-production-capstone](courses/12-production-capstone/) | 生产化 Capstone：多源 FastAPI 服务 → Bearer/JWT 认证与 ACL/缓存/限流 → OIDC RS256/JWKS → 审计哈希链 → PII 脱敏与删除合规整合 → trace → 回归门禁 → 压测与容量规划指南 | 6/6 课可运行 + 清单 + 容量指南 | FastAPI :8011 + qwen3 |

## RAG 全栈地图

这张图把「工程分层」和「演进路线」放在一起：纵向是 RAG 全栈，横向是不同阶段的代表方法；课程编号标在对应层上。

如果本地 Markdown 预览不渲染 Mermaid，可以看下面这张纯文本版本：

```text
数据层（Course 09）
  文档 / 代码 / 表格 / 图片
  → 解析 · 清洗 · 去重 → 分块 · 元数据 · 版本
        ↓
检索层（Course 02–04、09）
  索引 BM25 / Dense / Hybrid
  → 查询理解 rewrite / HyDE / route
  → 排序 rerank / MMR / filter
        ↓
生成层（Course 01–02）
  上下文组装 / 压缩 → LLM 生成 · 引用 · 拒答
        ↓
系统层（Course 05–08）
  评测 → 生产 → 更新 → 自进化 / RSI

分支：图 / 本体（03）· Agentic / MCP（01/03/04）· LLM Wiki（03）
```

GitHub 会渲染下面的 Mermaid 版本：

```mermaid
flowchart TB
    subgraph 数据层
        A["文档 / 代码 / 表格 / 图片"]
        B["解析 · 清洗 · 去重<br/>Course 09"]
        C["分块 · 元数据 · 版本<br/>Course 02 / 09"]
        A --> B --> C
    end

    subgraph 检索层
        D["索引<br/>BM25 / Dense / Hybrid<br/>Course 02"]
        E["查询理解<br/>rewrite · HyDE · route<br/>Course 02–03"]
        F["排序<br/>rerank · MMR · filter<br/>Course 02–03"]
        C --> D --> E --> F
    end

    subgraph 生成层
        G["上下文组装 / 压缩"]
        H["LLM 生成 · 引用 · 拒答<br/>Course 01–02"]
        F --> G --> H
    end

    subgraph 系统层
        I["评测<br/>hit@k · judge · RAGAS<br/>Course 05"]
        J["生产<br/>trace · cost · gate<br/>Course 06"]
        K["更新<br/>增量 · 版本 · 蓝绿<br/>Course 07"]
        L["自进化<br/>harness · ontology · RSI<br/>Course 08"]
        H --> I --> J --> K --> L
    end

    subgraph 分支
        M["图 / 本体<br/>GraphRAG · Ontology<br/>Course 03"]
        N["Agentic<br/>plan · tools · MCP<br/>Course 01 / 03 / 04"]
        O["LLM Wiki<br/>知识编译<br/>Course 03"]
    end

    D -.-> M
    E -.-> N
    K -.-> O
```

### 演进时间线

| 阶段 | 代表方法 | 我们的覆盖 |
| ---- | -------- | ---------- |
| 经典 IR（1990s–） | TF-IDF、BM25、倒排索引、nDCG/MRR | Course 02 |
| Neural IR（2019–21） | DPR、FiD、REALM/Atlas、RETRO | Course 03 时间线 |
| Naive RAG（2020） | RAG（Lewis et al.）、检索 + 生成 | Course 02 |
| Advanced RAG（2023–24） | query rewrite、HyDE、Multi-Query、hybrid、rerank、Contextual Retrieval、Self-RAG/CRAG/FLARE/IRCoT | Course 02/03（部分为概念） |
| Graph / 结构化（2024–25） | GraphRAG、LightRAG、HippoRAG、RAPTOR、Ontology | Course 03 |
| Agentic / Auto（2024–26） | Agentic RAG、Adaptive-RAG、AutoRAG、MCP、planner/supervisor | Course 03/04 |
| 编译 / 记忆（2025–26） | LLM Wiki、长上下文、MemGPT/Letta、context engineering | Course 03/04/07 |
| 决策模型检索（2026） | SAG2：BM25 + JEV 决策模型 | Course 03 Lesson 08（本地近似） |
| 自进化（2026） | RSI-Env、Self-Evolving Harness、MetaRSI、CoRSI | Course 08 |
| 评测 / 生产（贯穿） | BEIR/MTEB/KILT、RAGAS、tracing、增量索引 | Course 05/06/07 |

### 全栈矩阵

| 层 | 关键问题 | 代表方法 | 已覆盖 | 缺口 / 候选 |
| -- | -------- | -------- | ------ | ------------ |
| 数据接入 | 文档怎么进来？ | PDF/OCR/表格/图片、Docling、MinerU、Marker、Unstructured | Markdown、PDF/表格解析、扫描件 OCR（macOS Vision 清晰/旋转/低清对比，09）、解析工具选型笔记（09） | P1：真实重型解析器（Docling/MinerU/Marker）实测、图片/图表 VLM 理解 |
| 分块与元数据 | 怎么切？ | 语义分块、Late Chunking、Contextual Retrieval、Parent-child、RAPTOR | 标题分块、Parent-child、程序化/LLM Contextual Retrieval（09，LLM 版 BM25 MRR 0.833、Dense 0.802）、RAPTOR、语义分块 + fixed-size 对照 | P1：Late Chunking（需 token 级 embedding）、增量摘要 |
| 索引与检索模型 | 怎么找？ | BM25、Dense、Hybrid、SPLADE、ColBERT、ColPali、HNSW/IVF/PQ | BM25/Dense/Hybrid + RRF、IVF/PQ、SPLADE-lite、FAISS HNSW/IVF/PQ（09） | **P0**：真正的 SPLADE/ColBERT；P1：ColPali 实作 |
| 查询理解 | 问得清楚吗？ | Multi-Query、HyDE、查询分解、step-back、Adaptive-RAG、RAG-Fusion | Multi-Query / HyDE、路由/分解/对话改写/Adaptive-RAG/step-back/RAG-Fusion、训练型 softmax 分类器（10） | P1：真实人工标注训练分类器 |
| 排序与上下文 | 怎么排、怎么放？ | cross-encoder、LLM rerank、MMR、metadata filter、self-query、压缩 | LLM rerank、MMR、self-query（09）、cross-encoder/LambdaMART（demo）、上下文压缩（10） | P1：领域微调 reranker |
| 生成与归因 | 怎么答？ | grounded generation、citation、abstention、CoVe、RAFT | 引用、LLM judge、拒答、引用归因检查（有引用 80% vs supported 40%）、CoVe（Direct 1.0 call vs CoVe 3.8 calls，均 4/4 修正）（10） | P1：NLI 细粒度归因/span 定位、CoVe 难例、RAFT 实际微调 |
| 图 / 本体 / 层级 | 关系型知识 | GraphRAG、LightRAG、HippoRAG、RAPTOR、Ontology、Neo4j | GraphRAG mini、Ontology/严格本体、RAPTOR（09）、HippoRAG-lite（PPR）/LightRAG-lite（双级关键词）（03） | P1：Neo4j/图数据库、增量图、真实实体消歧 |
| Agentic / 工具 | 自主检索与工具 | ReAct、Agentic RAG、Self-RAG、CRAG、FLARE、IRCoT、MCP | Agent loop、Agentic RAG、手写 MCP、官方 MCP SDK 2.3（14/14 PASS）、streamable HTTP 传输（8/8 PASS，stdio 0.714ms vs HTTP 2.563ms）、planner/supervisor、Self-RAG/CRAG/Adaptive-RAG/IRCoT/FLARE-lite（10）、BM25 工具检索与并行 DAG（04，顺序 1.27s → 并行 0.71s） | P1：MCP 鉴权/OAuth 与中间件、跨进程 MCP 并行客户端、工具审批流 |
| 记忆 / 长上下文 | 记住还是放下？ | MemGPT/Letta、Mem0/Zep、LLMLingua、长上下文、context engineering | 截断/摘要、LLM Wiki、对话记忆/抽取压缩/长期记忆/长上下文对比、MemGPT-lite core+archival+事实更新（10） | P1：Letta/Mem0/Zep 真实框架、LLMLingua |
| 评测 | 好不好？ | hit@k/MRR/nDCG、BEIR/MTEB/KILT、RAGAS/TruLens/DeepEval、CRUD-RAG/FRAMES/MultiHop-RAG | 自建检索/答案/judge/回归、BEIR 风格、RAGAS 风格、在线 A/B、113 条合成评测 + bootstrap、judge 人工校准/kappa/ECE、judge 位置/冗长偏差检测（05，位置一致 6/6，冗长被选 6/8）、MTEB-style 六任务 embedding 评测、真实 BEIR SciFact BM25/Dense/Hybrid 0.6602/0.7062/0.7200、BM25F+RM3 0.6728、Learned rerank 0.7315、LambdaMART 0.7485 / depth-100 0.7566 / +MiniLM depth-20 0.7528、depth-100 0.7562、Neural CE BGE 0.7212 / MiniLM 0.7047、LLM rerank 无增益（demo） | P0：官方 MTEB 任务实测；P1：更大规模人工校准、TruLens/DeepEval |
| 生产 / 可观测 | 能上线吗？ | trace、cost、gate、FastAPI、限流、缓存、GPU 批处理 | trace/cost/regression/FastAPI、多源服务/ACL/缓存/限流（12） | P1：向量库运维、GPU 批处理、分布式 trace/多租户 |
| 更新 / 版本化 | 数据变了怎么办？ | incremental indexing、upsert/delete、blue-green、CRUD tests、lineage | Course 07 全部 | P1：图/本体增量、权限与删除合规 |
| 自进化 / RSI | 系统能改自己吗？ | RSI-Env、Self-Evolving Harness、MetaRSI、CoRSI | 版本化产物、harness 变异、本体演化、RSI loop、LLM 自动提案 + 评测门禁（08） | P2：自动改 harness/代码、评测器演化 |
| 安全 / 权限 | 可信吗？ | 间接提示注入、RAG poisoning、ACL、多租户、PII、删除合规、JWT/OIDC、审计 | 生产检查清单、注入/ACL/投毒/PII/删除（10）、Token 认证/ACL/限流（12）、HS256 JWT + kid 轮换 + scope + 审计哈希链 + 删除、OIDC RS256 + JWKS 公钥缓存/轮换/吊销、整合加固服务（OIDC+审计+PII+删除，19/19 PASS）（12） | P1：接真实 OIDC IdP、KMS、token 吊销/刷新、持久化审计与完整合规 |
| 多模态 / 领域 | 非文本场景 | PDF/图表/图片/视频/音频、代码 RAG、SQL/表格 RAG、RAFT | 代码符号级更新、PDF/表格、扫描件 OCR（09）、ColPali 笔记、代码/表格/caption-OCR/Capstone、RAFT 数据构造与干扰实验、多表 SQL JOIN、AST 代码调用图（11） | P1：真实 VLM/图表理解、tree-sitter/LSP 多语言调用图、实际 RAFT 微调 |
| 框架 / 生态 | 用什么工具？ | LangChain、LlamaIndex、Haystack、DSPy、RAGFlow、Dify | 刻意手写、最小契约、框架笔记（11）、LangChain/LlamaIndex/Haystack/DSPy 实测（demo）、DSPy 本地 qwen3 实跑 BootstrapFewShot（zero-shot 100% vs optimized 100%，无增益） | P1：RAGFlow/Dify 等平台实测、GEPA/MIPROv2 更难任务优化 |

### 候选扩展优先级

| 优先级 | 方向 | 为什么 | 状态 |
| ------ | ---- | ------ | ---- |
| P0 | 文档解析 + 表格/多模态 | 真实 RAG 的第一道坎，Markdown 语料掩盖了它 | 🟡 09 完成 PDF/表格 + 扫描件 OCR（清晰 100% / 旋转 90% / 低清 80% 关键词召回）+ 工具笔记；真实图表 VLM/重型解析器实测待补 |
| P0 | Contextual Retrieval、RAPTOR、parent-child | 对召回的提升往往比换 embedding 更直接 | ✅ 09 完成 |
| P0 | cross-encoder rerank、MMR、self-query | 排序与过滤是精度的关键 | ✅ 09 MMR/self-query；demo 完成 cross-encoder/LambdaMART rerank |
| P0 | 查询分解、Adaptive-RAG 路由 | 多跳与混合难度查询的基础 | 🟡 路由/分解/Adaptive-RAG 简化版/step-back/RAG-Fusion/训练型 softmax 分类器（10，合成数据 80% vs 规则 100%）；真实标注训练待补 |
| P0 | Self-RAG、CRAG、Adaptive-RAG | 让检索知进退，减少无效检索 | 🟡 Self-RAG/CRAG/Adaptive-RAG 简化版 + 训练型分类器完成（10）；完整版待补 |
| P0 | RAG 安全：间接注入、投毒、ACL | 上线前必须处理 | 🟡 注入/ACL/投毒/PII/删除/Token/HS256 JWT/scope/审计哈希链/删除/OIDC RS256+JWKS/整合加固服务（19/19）完成（10/12）；真实 OIDC IdP/KMS/吊销刷新/持久化合规待补 |
| P0 | 标准评测：BEIR/MTEB/RAGAS + 在线 A/B | 从“自建指标”走向可横向比较 | 🟡 05 + demo 完成 BEIR SciFact/RAGAS/A-B/合成/judge 人工校准/judge 位置与冗长偏差/MTEB-style 六任务（检索 0.810、STS 0.792、句对 AP 0.947、分类 37.5%、聚类 ARI 0.255）；官方 MTEB 任务与更大规模人工校准待补 |
| P1 | SPLADE、ColBERT、ColPali | 检索模型与多模态检索的进阶路线 | 🟡 SPLADE-lite/句级 MaxSim/ColPali 笔记；真模型待补 |
| P1 | 记忆、上下文压缩、长上下文 | 多轮与长文档场景的核心 | 🟡 对话记忆/抽取压缩/长期记忆/长上下文对比/MemGPT-lite core+archival+冲突更新（10，5 题正确率 100% vs 全历史 80%，上下文 137 vs 218 字符）；Letta/Mem0/Zep、LLMLingua 待补 |
| P1 | 向量库、索引算法、GPU 服务 | 从本地 demo 走向生产 | 🟡 IVF/PQ/HNSW/FAISS 完成（09）；GPU 服务/向量库运维待补 |
| P1 | 代码 RAG、SQL/表格 RAG、RAFT | 领域落地的高频需求 | 🟡 代码/表格/多模态 Capstone + RAFT 风格 SFT 数据构造/干扰 prompt 实验（答案 100%，引用正确 6/8）+ 多表 SQL（0%→100%，带错误重试/表白名单）+ AST 调用图（Flat 57%→Graph 100%，11）；实际 RAFT LoRA 微调/真实视觉模型待补 |
| P2 | LightRAG/HippoRAG/Neo4j、合成数据、主动学习 | 更复杂的图与数据飞轮 | 🟡 HippoRAG-lite/LightRAG-lite 完成（03，5 条多跳：Dense 100%/MRR 0.672，Hippo 90%/0.594，Light 90%/0.622）；合成查询（05 113 条）、RAFT SFT 数据（11 16 条）、主动学习（10，预算 24：不确定性 93.8% vs 随机 90.7%）已做；Neo4j 待补 |
| P2 | LLM 自动提出变异、自动改 harness | 更激进的 RSI，风险也更高 | 🟡 LLM 提案 + policy/评测门禁 demo 完成（08）；自动改 harness/代码、评测器演化待补 |

> 这张地图是活文档：新增课程或分支时，同步更新对应的层、课程编号和缺口优先级。

## Demo（demos/）

独立实验与测试 demo。

| 目录 | 说明 | 端口 | 状态 | 备注 |
| ---- | ---- | ---- | ---- | ---- |
| [demos/framework-compare](demos/framework-compare/) | 自写契约 vs LangChain vs LlamaIndex vs Haystack vs DSPy | — | 可运行 | 同一 BM25，hit@4 均 100%；依赖 98 个；延迟 0.036–0.076ms；DSPy DummyLM 验证契约 + qwen3 BootstrapFewShot 实跑（100%→100%，4 demos 无增益） |
| [demos/beir-bm25](demos/beir-bm25/) | BEIR SciFact 真实 BM25/Dense/Hybrid 评测 | — | 可运行 | 5,183 docs / 300 test queries；nDCG@10 0.6602 / 0.7062 / 0.7200；BM25F+RM3 0.6728；Learned rerank 0.7315；LambdaMART 0.7485 / depth-100 0.7566；LambdaMART+MiniLM depth-20 0.7528 / depth-100 0.7562；Neural CE BGE 0.7212 / MiniLM 0.7047；LLM rerank 无增益 |

## Playground

`playground/` 为临时试验区，内容不提交 git；成熟后迁入 `demos/` 并登记到上表。

## Roadmap

- **Course 03：RAG 演进史** —— 已完成 9 课 + 时间线：Advanced RAG、GraphRAG、Ontology、严格本体（domain/range + is_a 推理）、AutoRAG、Agentic RAG、LLM Wiki、SAG2-lite、HippoRAG-lite（PPR）与 LightRAG-lite（双级关键词）、演进时间线与选型决策表。
- **Course 04：MCP 与多 Agent** —— 已完成：手写 MCP 子集（tools/resources/prompts）、planner-executor、supervisor-reviewer、成本笔记、工具检索（28 工具 BM25 hit@1 90%/hit@3 100%，prompt 875→134 字符）与并行 DAG 编排（1.27s→0.71s，1.78×）、官方 MCP SDK 2.3（MCPServer/Client，14/14 PASS）、streamable HTTP 传输（:8013，8/8 PASS，stdio 0.714ms vs HTTP 2.563ms）。
- **Course 05：评测与对比** —— 已完成 11 个代码课 + 指南：检索指标、答案评测、评审可靠性、单/多 Agent 对比、BEIR 风格 qrels/run、RAGAS 风格 context P/R/faithfulness、在线 A/B、113 条合成评测与 bootstrap 显著性、LLM judge 人工校准（kappa/ECE）、MTEB-style 六任务 embedding 评测（含查询指令消融）、judge 位置/冗长偏差检测（位置一致 6/6、冗长被选 6/8）；结果见课程 README。
- **Course 06：生产化与可观测性** —— 已完成：trace/span、成本延迟面板、回归门禁、故障注入、FastAPI 服务与生产检查清单。
- **Course 07：增量索引与知识更新** —— 已完成：content_hash 变更检测、增量建索引、CRUD/回归测试、蓝绿切换与缓存失效、代码符号级更新。
- **Course 08：自进化 Agent 与 RSI** —— 已完成：版本化产物、harness 变异与评测门禁、本体演化与迁移、policy 隔离与回滚、LLM 自动提出 harness 变异（qwen3 提案，4 个候选中 dense top_k=6 以 MRR 0.773 胜出并被接受）；结果见课程 README。
- **Course 09：RAG 数据与检索质量** —— 已完成 10 课 + 2 篇笔记：PDF/表格解析、扫描件 OCR（macOS Vision：清晰 100% / 旋转 3° 90% / 低清模糊 80% 关键词召回）、Parent-child/Contextual、LLM 生成版 Contextual Retrieval（57 块缓存，BM25 MRR 0.833 / Dense 0.802 vs 程序化前缀 0.812/0.813）、语义分块 + fixed-300 对照（语义 39 块 Dense MRR 0.807，固定长度 19 块 0.938，说明收益主要来自更大块）、RAPTOR、LLM rerank/MMR/self-query、SPLADE-lite/句级 MaxSim、IVF/PQ、FAISS Flat/IVF/PQ/HNSW、Docling/MinerU 等解析工具选型；结果见课程 README。
- **Course 10：自适应 RAG、可靠性与安全** —— 已完成 15 课 + 清单：查询路由、查询分解、Self-RAG/CRAG、对话记忆、上下文压缩、间接注入与 ACL、Adaptive-RAG 复杂度分类、投毒/PII/删除合规、step-back/RAG-Fusion、IRCoT/FLARE-lite、长期记忆、长上下文对比、训练型复杂度分类器（合成 88 条训练，留出 80% vs 规则 100%）、MemGPT/Letta 风格分层记忆（core+archival+冲突更新，100% vs 全历史 80%）、主动学习（不确定性/多样性采样，预算 12 提升约 7.5–8pp）、引用归因检查与 CoVe（有引用 80% 但 supported 40%；Direct 与 CoVe 均修正 4/4，CoVe 平均 3.8 次调用）；结果见课程 README。
- **Course 11：领域 RAG 与 Capstone** —— 已完成 8 课 + 框架笔记：代码 AST 符号检索、表格 text-to-SQL、多模态 caption/OCR、管道契约、多源 Capstone、RAFT 风格 SFT 数据构造（16 条）与干扰文档 prompt 级实验（引用正确 6/8）、多表 SQL JOIN/聚合/表名白名单/重试（Naive 0% → SQL 100%）、AST 代码调用图（Flat 57% → Call graph 100%）；结果见课程 README。
- **Course 12：生产化 Capstone** —— 已完成 6 课 + 清单 + 容量指南：多源 FastAPI 服务、Bearer token 认证、ACL/缓存/限流、trace/stats、11 条回归门禁、HS256 JWT（kid 轮换/scope/aud/exp）、审计哈希链与删除合规（23/23）、OIDC 风格 RS256 + JWKS 公钥缓存/轮换/吊销/算法混淆防护（16/16）、整合加固服务（OIDC+审计+PII 脱敏+缓存/删除，19/19）、压测与容量规划指南（测试分层/SLO 模板/流量模型/资源规格矩阵/指标体系/容量换算与坑清单）；结果见课程 README。
- **Demo：framework-compare** —— 已完成：同一 BM25 下自写契约 vs LangChain vs LlamaIndex vs Haystack vs DSPy 的依赖、延迟与代码量对比；DSPy 用 DummyLM 验证 Signature/Module/RetrieverModel 契约，并用本地 qwen3 实跑 BootstrapFewShot 优化（6 工具多选路由，zero-shot 100% vs optimized 100%，注入 4 demos 无额外收益）。
- **Demo：beir-bm25** —— 已完成：BEIR SciFact 真实数据，5,183 docs / 300 test queries；BM25/Dense/Hybrid nDCG@10 0.6602 / 0.7062 / 0.7200，BM25F+RM3 0.6728，Learned rerank 0.7315，LambdaMART 0.7485 / 候选深度 100 时 0.7566 / +MiniLM depth-20 0.7528、depth-100 0.7562；Neural CE BGE 0.7212 / MiniLM 0.7047；qwen3 listwise rerank 未提升（40 条子集）。
- **核心课程 01–12 已完成**。后续按 P1/P2 选做：官方 MTEB 任务、更大规模人类校准、更多框架（RAGFlow/Dify、DSPy 真实优化器）、分布式部署、长期记忆、真实视觉 RAG。

## GitHub 推送说明（网络受限环境）

- 不设置全局代理；推送时使用**一次性本地代理参数**（需本机代理软件监听 7890 端口）；
- 推送前检查：`nc -z -w 2 127.0.0.1 7890`（代理未开启时直连大概率 `SSL connection timeout`）；
- 推送命令（`-c` 只对这条命令生效，不改全局 git 配置）：

```bash
git -c http.proxy=http://127.0.0.1:7890 -c https.proxy=http://127.0.0.1:7890 push origin main
```

- 本地 `add / commit / status` 不需要代理；
- 推送后用 `git status -sb` 确认本地与 `origin/main` 已同步（`git push | tail` 会掩盖失败退出码）。
