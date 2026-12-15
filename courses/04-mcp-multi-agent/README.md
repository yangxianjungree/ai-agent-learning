# Course 04：MCP 与多 Agent

从工具协议到协作编排：先手写一个最小 MCP（Model Context Protocol）服务端/客户端，
再把多个 Agent 组合成流水线与团队，并观察多 Agent 的成本。

## 为什么手写 MCP

生产环境应使用官方 Python SDK（`mcp`）。本课程手写 JSON-RPC over stdio 的教学子集：

- `initialize` / `notifications/initialized`
- `tools/list`、`tools/call`
- `resources/list`、`resources/read`
- `prompts/list`、`prompts/get`

目的是让协议本身可见：消息长什么样、客户端与服务端各自负责什么。

## MCP 三个核心概念

| 概念 | 谁触发 | 作用 |
| ---- | ------ | ---- |
| tools | 模型决定 | 可执行的动作：查时间、计算、检索 |
| resources | 应用决定 | 可读取的数据：语料文档、目录、说明 |
| prompts | 应用决定 | 可复用的提示模板 |

传输：本地用 stdio，远程通常用 HTTP。本课程全部走 stdio。

## 文件与课程

| # | 文件 | 内容 |
| - | ---- | ---- |
| 01 | `01_tools_agent.py` | Agent 通过 MCP 调用 tools（时间/计算/检索） |
| 02 | `02_resources_prompts_agent.py` | 读取 resources、使用 prompts |
| 03 | `03_planner_executor.py` | 规划者-执行者多 Agent，工具来自 MCP |
| 04 | `04_supervisor_reviewer.py` | 主管-研究员-写手-评审，评审触发修订 |
| 05 | `05_cost_notes.md` | 多 Agent 的成本与适用场景 |
| 06 | `06_tool_retrieval_parallel.py` | 工具检索（BM25）与并行 DAG 编排 |
| 07 | `07_official_mcp_sdk.py` + `mcp_official_server.py` | 官方 MCP SDK 2.x（MCPServer/Client）对照 |
| 08 | `08_mcp_http_transport.py` + `mcp_official_http_server.py` | streamable HTTP 传输（localhost:8013）与 stdio 延迟对比 |

公共代码：

- `mcp_lite.py`：最小 MCP 服务端/客户端 + Schema 转换
- `mcp_server.py`：教学服务端（tools / resources / prompts）
- `rag_common.py`：语料加载与 BM25（从 Course 02 复制）
- `data/`：16 篇中文语料（从 Course 02 复制，遵守目录隔离）

## 环境

```bash
brew services start ollama
uv sync
```

- 生成模型：`qwen3:8b`
- 不需要 embedding 模型（本课程检索只用 BM25）
- 协议 SDK：手写 `mcp_lite.py` + 官方 `mcp 2.3.0`（Lesson 07）
- 端口：`8013`（Lesson 08 的 streamable HTTP 服务，仅绑定 127.0.0.1，脚本结束自动关闭）

## 运行

```bash
cd courses/04-mcp-multi-agent
uv run python 01_tools_agent.py
uv run python 02_resources_prompts_agent.py
uv run python 03_planner_executor.py
uv run python 04_supervisor_reviewer.py
uv run python 06_tool_retrieval_parallel.py
uv run python 07_official_mcp_sdk.py
uv run python 08_mcp_http_transport.py
```

## 已验证的结果：Lesson 08

streamable HTTP（服务端 `mcp_official_http_server.py`，客户端 `mcp.Client("http://127.0.0.1:8013/mcp")`），
自动化启动/关闭子进程，8/8 项检查通过：

- HTTP 握手 server_info 正确；tools/resources/prompts 全链路可用；
- 非法表达式返回 ToolError；
- 20 次 calculate 平均延迟：stdio 0.714ms/call，streamable HTTP 2.563ms/call（3.59×，本机小样本）；
- 说明：streamable HTTP 用单一 `/mcp` 端点承载请求/响应/流式事件；
  远程部署需要 TLS、鉴权/OAuth、Origin 校验、限流与请求体大小限制。

## 已验证的结果：Lesson 07

官方 MCP SDK `mcp 2.3.0`（`mcp.server.mcpserver.MCPServer` 取代旧 FastMCP 命名）
通过 stdio 连接 `mcp_official_server.py`，14/14 项检查通过：

- initialize 返回 `server_info`（`course04-official-demo` 0.1.0）与 capabilities；
- tools/list 3 个工具（`get_current_time` / `calculate` / `search_corpus`），
  带描述与 input_schema；
- tools/call：`12 * 3 + 4 = 40`（含 `structured_content.result`）、
  `(12 + 3) * 4 = 60`、`sqrt(16) = 4`；非法表达式 `__import__('os')...`
  被拒绝（`is_error`，`ToolError`）；
- resources/list + read：`mcp://docs/guide` 返回指南文本；
- prompts/list + get：`summarize_doc` 渲染 `doc` 参数；
- 对比手写 `mcp_lite.py`：官方 SDK 隐藏握手/编解码细节，支持
  structured_content、错误结果、SSE / streamable HTTP、异步客户端、中间件、
  缓存与鉴权；手写版只覆盖 stdio 最小子集。

## 已验证的结果：Lesson 06

**工具检索**：28 个工具目录、10 条请求

- BM25 hit@1：9/10（90%）；hit@3：10/10（100%）
- 唯一 top-1 失误：`给同事发一封邮件说明会议改期` 把 `book_meeting_room` 排第一，
  `send_email` 排第二（两者都含“会议/邮件”相关词）

**LLM 选工具**（前 6 条查询）：

| 条件 | 选择准确率 | 平均 prompt 字符 |
| ---- | ---------- | ---------------- |
| 全部 28 个工具 | 6/6 (100%) | 875 |
| BM25 检索 top-5 | 6/6 (100%) | 134 |

说明：小工具集上准确率都饱和，检索的价值主要是把 prompt 压到约 15%；
工具更多/更相似时检索能减少干扰，但也要防止检索漏掉正确工具。

**并行编排**：weather(350ms)、stock(300ms)、docs(250ms) 独立；
summary 依赖三者(200ms)；email 依赖 summary(150ms)

| 执行方式 | 耗时 |
| -------- | ---- |
| 顺序执行 | 1.27s |
| 按层并行 | 0.71s |
| 加速比 | 1.78×；结果一致 True |

依赖屏障：summary 必须等三个独立任务完成，email 必须等 summary；
并行还要加 max_workers、超时、取消、限流、去重与局部失败处理。

## 课程进度

| # | 状态 |
| - | ---- |
| 01 tools | ✅ 可运行 |
| 02 resources / prompts | ✅ 可运行 |
| 03 planner-executor | ✅ 可运行 |
| 04 supervisor-reviewer | ✅ 可运行 |
| 05 cost notes | ✅ 已完成 |
| 06 工具检索/并行编排 | ✅ 可运行 |
| 07 官方 MCP SDK | ✅ 可运行 |
| 08 streamable HTTP | ✅ 可运行 |

## 每课要搞懂的问题

1. **tools**：模型请求工具调用时，MCP 客户端发出了什么消息？服务端返回什么？
2. **resources / prompts**：为什么 resources 不由模型主动读取？prompt 模板如何复用？
3. **planner-executor**：规划错误如何影响后续步骤？多 Agent 比单 Agent 多花了什么？
4. **supervisor-reviewer**：评审能发现哪类问题？评审与修订的成本是什么？
5. **选型**：什么任务值得引入多 Agent？什么任务单 Agent 就够了？
6. **工具检索/并行**：工具很多时为什么先做检索？并行 DAG 里哪些任务不能并行？
   并行执行要处理哪些失败、限流与幂等问题？
7. **官方 SDK**：MCPServer/Client 相比手写 JSON-RPC 省了哪些工作？
   structured_content、错误结果和 SSE / streamable HTTP 分别解决什么？
8. **HTTP 传输**：streamable HTTP 为什么用单一 /mcp 端点？
   远程 MCP 需要补哪些安全与运维（TLS、鉴权、Origin、限流、恢复）？
