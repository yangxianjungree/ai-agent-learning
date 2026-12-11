# Course 06：生产化与可观测性

把前五门课的 Agent 能力推向可运行的服务形态：

- 结构化追踪：trace / span / JSONL 落盘
- 成本与延迟面板：按任务统计调用、token、耗时
- 评测回归门禁：指标下降即失败
- 故障注入：非法 JSON、工具超时、上下文超限的降级
- HTTP 服务：FastAPI + 限流 + 并发上限 + trace 查询

## 课程

| # | 文件 | 主题 |
| - | ---- | ---- |
| 01 | `01_tracing.py` | 给 Agent 加 trace/span，输出耗时与 token |
| 02 | `02_cost_latency.py` | 成本与延迟面板，定位最贵的调用 |
| 03 | `03_regression_gate.py` | 评测基线 + 回归门禁（支持模拟回归） |
| 04 | `04_fault_injection.py` | 三类故障与降级策略 |
| 05 | `05_http_service.py` | FastAPI 服务：/ask、/traces、/stats、限流 |
| 06 | `06_production_checklist.md` | 生产化检查清单 |

公共模块：

- `tracing.py`：最小 trace/span 实现 + JSONL 持久化
- `agent_core.py`：带追踪的模型调用、工具执行、agent loop
- `rag_common.py` / `data/`：从 Course 02 复制（BM25 检索工具）

## 环境

```bash
brew services start ollama
uv sync
```

模型：`qwen3:8b`。本课程不新增模型。

## 运行

```bash
cd courses/06-production
uv run python 01_tracing.py
uv run python 02_cost_latency.py
uv run python 03_regression_gate.py
uv run python 03_regression_gate.py --simulate-regression
uv run python 04_fault_injection.py
uv run python 05_http_service.py   # 然后 curl /ask
```

HTTP 服务测试：

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"现在北京时间几点？距离明天 0 点还有多少分钟？"}'
```

## 课程进度

| # | 状态 |
| - | ---- |
| 01 tracing | ✅ 可运行 |
| 02 cost/latency | ✅ 可运行 |
| 03 regression gate | ✅ 可运行 |
| 04 fault injection | ✅ 可运行 |
| 05 http service | ✅ 可运行 |
| 06 checklist | ✅ 已完成 |

## 每课要搞懂的问题

1. **追踪**：一次任务应该拆成哪些 span？哪些属性必须记录？
2. **成本/延迟**：延迟主要由哪一层贡献？优化前应该先看什么？
3. **回归门禁**：阈值怎么定？为什么必须用独立评测集？
4. **故障注入**：工具错误应该抛给用户，还是回传给模型？
5. **服务化**：并发、限流、超时、降级之间如何配合？
