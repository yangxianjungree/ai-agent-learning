# AI Agent 学习

AI Agent 开发学习仓库。每个课程 / demo 位于独立子目录，互不影响；仓库规则见 [CLAUDE.md](CLAUDE.md)。

## 课程（courses/）

系统性课程，按学习顺序编号。

| 编号 | 目录 | 主题 | 状态 | 备注 |
| ---- | ---- | ---- | ---- | ---- |
| 01 | [courses/01-agent-from-scratch](courses/01-agent-from-scratch/) | 从零手写 Agent：最简调用 → 工具调用 → agent loop → 记忆 → 迷你 agent | 5/5 demo 可运行 | 本地 Ollama qwen3:8b |
| 02 | [courses/02-rag-from-scratch](courses/02-rag-from-scratch/) | 从零手写 RAG：BM25 → 向量检索 → 分块评测 → 混合重排 → Agentic RAG → 答案评测 | 6/6 demo 可运行 | 复用 qwen3:8b + qwen3-embedding:0.6b |
| 03 | [courses/03-rag-evolution](courses/03-rag-evolution/) | RAG 演进史：Naive → Advanced → GraphRAG → 本体/AutoRAG/Agentic → LLM Wiki → SAG2-lite | 9/9 课已完成 | 复用 qwen3:8b + qwen3-embedding:0.6b |
| 04 | [courses/04-mcp-multi-agent](courses/04-mcp-multi-agent/) | MCP 与多 Agent：手写 MCP 子集 → tools/resources/prompts → 规划者-执行者 → 主管-评审 | 4/4 课可运行 | 复用 qwen3:8b |
| 05 | [courses/05-evaluation](courses/05-evaluation/) | 评测与对比：检索指标 → 答案评测 → 评审可靠性 → 单/多 Agent 对比 | 4/4 课可运行 | 复用 qwen3:8b + qwen3-embedding:0.6b |
| 06 | [courses/06-production](courses/06-production/) | 生产化与可观测性：追踪 → 成本/延迟 → 回归门禁 → 故障注入 → HTTP 服务 | 5/5 课可运行 | 复用 qwen3:8b + FastAPI |
| 07 | [courses/07-incremental-rag](courses/07-incremental-rag/) | 增量索引与知识更新：变更检测 → 增量构建 → CRUD 测试 → 蓝绿切换 → 代码符号 | 5/5 课可运行 | 复用 qwen3-embedding:0.6b |
| 08 | [courses/08-self-evolving-agents](courses/08-self-evolving-agents/) | 自进化 Agent 与 RSI：版本化产物 → harness 变异 → 本体演化 → 评测门禁与回滚 | 4/4 课可运行 | 复用 qwen3-embedding:0.6b |

## Demo（demos/）

独立实验与测试 demo。

| 目录 | 说明 | 端口 | 状态 | 备注 |
| ---- | ---- | ---- | ---- | ---- |
| —    | —    | —    | —    | — |

## Playground

`playground/` 为临时试验区，内容不提交 git；成熟后迁入 `demos/` 并登记到上表。

## Roadmap

- **Course 03：RAG 演进史** —— 已完成 8 课：Advanced RAG、GraphRAG、Ontology、严格本体（domain/range + is_a 推理）、AutoRAG、Agentic RAG、LLM Wiki、演进时间线与选型决策表。
- **Course 04：MCP 与多 Agent** —— 已完成：手写 MCP 子集（tools/resources/prompts）、planner-executor、supervisor-reviewer，以及多 Agent 成本笔记。
- **Course 05：评测与对比** —— 已完成：检索指标、答案评测、LLM 评审可靠性、单 Agent vs 多 Agent 对比、评测设计指南。
- **Course 06：生产化与可观测性** —— 已完成：trace/span、成本延迟面板、回归门禁、故障注入、FastAPI 服务与生产检查清单。
- **Course 07：增量索引与知识更新** —— 已完成：content_hash 变更检测、增量建索引、CRUD/回归测试、蓝绿切换与缓存失效、代码符号级更新。
- **Course 08：自进化 Agent 与 RSI** —— 已完成：版本化产物、harness 变异与评测门禁、本体演化与迁移、policy 隔离与回滚。
