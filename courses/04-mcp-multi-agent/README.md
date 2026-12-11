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

## 运行

```bash
cd courses/04-mcp-multi-agent
uv run python 01_tools_agent.py
uv run python 02_resources_prompts_agent.py
uv run python 03_planner_executor.py
uv run python 04_supervisor_reviewer.py
```

## 课程进度

| # | 状态 |
| - | ---- |
| 01 tools | ✅ 可运行 |
| 02 resources / prompts | ✅ 可运行 |
| 03 planner-executor | ✅ 可运行 |
| 04 supervisor-reviewer | ✅ 可运行 |
| 05 cost notes | ✅ 已完成 |

## 每课要搞懂的问题

1. **tools**：模型请求工具调用时，MCP 客户端发出了什么消息？服务端返回什么？
2. **resources / prompts**：为什么 resources 不由模型主动读取？prompt 模板如何复用？
3. **planner-executor**：规划错误如何影响后续步骤？多 Agent 比单 Agent 多花了什么？
4. **supervisor-reviewer**：评审能发现哪类问题？评审与修订的成本是什么？
5. **选型**：什么任务值得引入多 Agent？什么任务单 Agent 就够了？
