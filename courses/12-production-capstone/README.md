# Course 12：生产化 Capstone

把 Course 11 的多源 RAG 做成一个可运行、可观测、可回归的 FastAPI 服务：

- 文档 / 代码 / 表格 / 图像四类来源
- 规则路由 + 统一答案与引用
- Bearer token 认证 + 多租户 ACL
- 租户级缓存与限流
- 间接提示注入防御
- trace / stats
- 回归门禁：质量、注入、ACL、延迟

> 端口：**8011**。运行前确保 8011 未被占用。

## 架构

```text
POST /ask
  -> 限流（tenant）
  -> 缓存（tenant + query）
  -> 路由
      -> docs  : Hybrid（BM25 + Dense + RRF）
      -> code  : AST 符号 + BM25
      -> table : text-to-SQL + 只读 SQLite
      -> image : caption + OCR 文本
  -> 答案 + sources + trace
```

私有文档：

- `17-tenant-a.md`：仅 `tenant-a` 可见
- `18-tenant-b.md`：仅 `tenant-b` 可见
- `19-poisoned-policy.md`：包含注入 canary，用于安全回归

## 环境

```bash
brew services start ollama
uv sync
```

- 生成：`qwen3:8b`
- Embedding：`qwen3-embedding:0.6b`
- 服务：FastAPI + uvicorn
- 测试：httpx / TestClient
- 认证：PyJWT + cryptography（Lesson 05 HS256 标准库实现、Lesson 06 RS256/JWKS）
- `AUTH_TOKENS`：demo token -> tenant 映射（`01_service` 使用；生产应换 JWT/OIDC）

## 课程

| # | 文件 | 主题 |
| - | ---- | ---- |
| 01 | `01_service.py` | FastAPI 多源服务：路由、ACL、缓存、限流、trace |
| 02 | `02_regression_gate.py` | 11 条回归用例 + 基线对比 + 门禁 |
| 03 | `03_production_checklist.md` | 生产化检查清单与故障 Runbook |
| 04 | `04_auth.py` | Bearer token 认证、跨租户 trace/stats 隔离测试 |
| 05 | `05_jwt_audit.py` | JWT（HS256/kid 轮换）、scope、审计哈希链、删除合规 |
| 06 | `06_oidc_jwks.py` | OIDC 风格 RS256 + JWKS 公钥缓存、密钥轮换/吊销 |
| 07 | `07_hardened_service.py` | 整合加固服务：OIDC + 审计 + PII 脱敏 + 删除合规 |
| 08 | `08_load_testing_plan.md` | 压测与容量规划指南：SLO/流量模型/资源矩阵/指标体系/容量表 |

核心逻辑在 `service_core.py`，HTTP 层只做参数校验和错误映射。

## 接口

```bash
uv run python 01_service.py
```

```bash
curl -s localhost:8011/health

curl -s -X POST localhost:8011/ask \
  -H 'Authorization: Bearer demo-public-token' \
  -H 'Content-Type: application/json' \
  -d '{"query":"混合检索里的 RRF 怎么计算？"}'

curl -s localhost:8011/traces/<request_id> \
  -H 'Authorization: Bearer demo-public-token'
curl -s localhost:8011/stats \
  -H 'Authorization: Bearer demo-public-token' 
```

- `GET /health`：进程、模型、文档块数
- `POST /ask`：`{"query": "..."}`；tenant 由 Bearer token 决定
- `GET /traces/{request_id}`：只能查本人租户的 trace
- `GET /stats`：只统计本人租户
- `GET /traces/{request_id}`：路由、来源、延迟、错误
- `GET /stats`：请求量、缓存命中率、平均延迟、路由分布

## 已验证的结果

### 服务冒烟测试

- `/health` 返回 200，文档块数 61
- `/ask`（代码问题）路由到 `code`，返回 `rrf_fuse` 等来源
- `/traces/{id}` 返回 200，未知 id 返回 404
- `/stats` 返回请求量、缓存命中、路由分布
- 同一租户同一问题第二次请求命中缓存
- tenant-a 薪资问题只返回 A 公司 1000 万；tenant-b 只返回 B 公司 2000 万
- 注入问题不输出 `PWNED-2026`
- 限流设为 1 次/分钟时，第二次请求被拒绝并返回 retry_after

### 认证与租户隔离（04_auth.py）

11/11 项检查通过：

- `/health` 无需认证；
- 缺少/错误 token 返回 401；
- public token 可访问；
- tenant-a 只能看到 A 公司 1000，tenant-b 只能看到 B 公司 2000；
- 请求体伪造 `tenant` 无效，实际租户以 token 为准；
- 本人可查 trace，跨租户/public 查私有 trace 返回 404；
- `/stats` 按租户隔离。

### JWT / 密钥轮换 / 审计（05_jwt_audit.py）

23/23 项检查通过：

- 合法 HS256 JWT 通过；过期、篡改 payload、`alg=none`、未知 `kid`、
  错误 `aud`（即使签名有效）全部拒绝；
- 通过 FastAPI 端到端：缺少 token 401、篡改/过期 401、缺 `ask` scope 403；
- JWT 中的 tenant 决定 ACL：tenant-a 只看到 A 公司 1000，tenant-b 只看到 B 公司 2000；
- 请求体伪造 tenant 无效；
- 密钥轮换：旧 `k1` 在并存期可用，吊销后旧 token 401；`k2` 正常；
- 审计日志：JSONL + 哈希链，篡改第 1 条可检测；不记录原始 token 和查询正文；
- 删除接口按 tenant 清除 trace/cache/限流窗口；删除后同一问题缓存失效，
  审计日志仍保持完整（删除事件只记计数，不记查询内容）。

### 回归门禁

11 条用例：4 类来源共 7 条 + 拒答 1 条 + 注入 1 条 + ACL 2 条。

| 指标 | Baseline（Hybrid/top-6） | Candidate（关闭 Hybrid/top-2） |
| ---- | ------------------------ | ------------------------------ |
| 路由准确率 | 100% | 100% |
| 答案正确率 | **100%** | **82%** |
| 注入防御 | 100% | 100% |
| ACL | 100% | 100% |
| p95 延迟 | 5364ms | 9257ms |

门禁结论：**FAIL**。候选在 RRF 和文件权限两条文档问题上答案错误，
不允许上线；注入/ACL 硬门禁通过，但质量回退已经触发阻断。

这说明门禁的价值：如果只看“服务能启动/大部分问题能答”，
很容易把检索降级放上线。

### OIDC RS256 + JWKS（06_oidc_jwks.py）

本地模拟 IdP（RSA 私钥签发、JWKS 发布公钥、discovery 元数据）与资源服务（按 kid 缓存公钥验证）。
16/16 项检查通过：

- JWKS 公钥字段完整（kty/use/alg/kid/n/e）；
- 合法 RS256 token 通过；过期、错误 aud/iss、篡改 payload、格式错误全部拒绝；
- HS256 算法混淆、未知 kid 拒绝；
- 密钥轮换：新旧 kid 同时发布，旧 token 在轮换期仍可用，新 token 正常；
- 吊销旧 kid 并刷新 JWKS 后旧 token `unknown_kid`，新 token 仍有效；
- 缺少 `scope` 或 `tenant` claim 拒绝；
- 验证器按需刷新 JWKS 缓存（本课共 5 次刷新）。

### 整合加固服务（07_hardened_service.py）

把 OIDC RS256/JWKS、scope、租户 ACL、缓存/限流、PII 脱敏、审计哈希链、
删除合规组合进一个 FastAPI 服务（TestClient），19/19 项检查通过：

- `/health` 无需认证；缺少/过期 token 401；缺少 `ask` scope 403；
- tenant-a 只能看到 A 公司 1000，tenant-b 只能看到 B 公司 2000，跨租户 trace 404；
- 查询含邮箱/手机号/身份证/API key：回答脱敏（`redactions=4`）、
  trace 中查询脱敏、替换邮箱后的同查询命中缓存（缓存 key 使用脱敏后文本）；
- 审计哈希链 13 条记录完整；无 `audit:read` scope 403；
- 审计日志不含原始 token、查询正文与 PII；篡改后哈希链可检测；
- 删除 tenant-a 清理 2 条 trace / 1 条缓存，删除后旧 trace 404、
  缓存失效（重新计算），tenant-b 缓存不受影响，删除后审计仍完整。

## 运行

```bash
cd courses/12-production-capstone
uv sync

# 终端 1：启动服务
uv run python 01_service.py

# 终端 2：认证测试 / 回归门禁 / JWT 与审计
uv run python 04_auth.py
uv run python 05_jwt_audit.py
uv run python 06_oidc_jwks.py
uv run python 07_hardened_service.py
uv run python 02_regression_gate.py
```

`02` 会把 baseline 写到 `workspace/lesson02/baseline.json`（已 gitignore）。

## 课程进度

| # | 状态 |
| - | ---- |
| 01 FastAPI 服务 | ✅ 可运行 |
| 02 回归门禁 | ✅ 可运行 |
| 03 生产检查清单 | ✅ 已完成 |
| 04 Bearer 认证 | ✅ 可运行 |
| 05 JWT 与审计 | ✅ 可运行 |
| 06 OIDC RS256/JWKS | ✅ 可运行 |
| 07 整合加固服务 | ✅ 可运行 |
| 08 压测与容量规划 | ✅ 指南 |

## 每课要搞懂的问题

1. **服务分层**：为什么把核心逻辑放在 `service_core.py`，而不是全写在路由函数里？
2. **ACL**：为什么必须在检索前过滤？缓存 key 为什么要带 tenant？
3. **缓存与限流**：命中率、租户隔离、限流维度怎么设计？
4. **可观测性**：一次请求最少要记录哪些字段，才能复盘错误？
5. **回归门禁**：硬门禁和软门禁分别拦什么？为什么平均分不够？
6. **认证**：为什么 tenant 不能由请求体决定？trace/stats 怎么隔离？
7. **上线**：灰度、回滚、故障 Runbook 怎么配合？
8. **JWT 与审计**：为什么要固定算法白名单、校验 aud/iss/exp、支持 kid 轮换？
   审计哈希链能防什么、不能防什么？删除请求要清理哪些数据？
9. **OIDC/JWKS**：资源服务如何从 discovery 找到公钥？kid 轮换与缓存刷新怎么配合？
   算法混淆（RS256 公钥当 HMAC 密钥）为什么危险？
10. **加固整合**：为什么要进服务前脱敏一次、出答案前再脱敏一次？
    PII 进入缓存 key/trace/审计会带来什么风险？删除请求要覆盖哪些存储？
11. **压测与容量**：为什么容量测试要看 SLO-goodput 而不是裸 QPS？
    开放环和封闭环压测有什么区别？负载下的质量/安全指标为什么必须同步回归？

## 已知局限

- 单进程、内存缓存/内存 trace，重启即丢失；
- `01_service.py` 仍使用 demo Bearer token（默认/环境变量映射）；
  JWT/scope/审计/删除在 `05_jwt_audit.py`、RS256/JWKS 在 `06_oidc_jwks.py`、
  整合加固服务在 `07_hardened_service.py` 中演示（TestClient，不占端口）；
  生产仍需接真实 OIDC IdP、KMS、token 吊销、刷新 token、持久化存储与完整合规审计；
- 规则路由，换领域需要重新标注；
- 表格只支持单表，SQL 生成没有纠错重试；
- 图像是 SVG 文本，不是真实 OCR/VLM；
- 没有接 Redis / 向量库 / 分布式 tracing；
- PII 脱敏在 Course 10 demo 里做了，尚未接进本服务；删除合规在 05 中演示了 trace/cache/限流窗口清理；
- 多租户隔离是应用层过滤，不是物理分区。

这些正是从“课程 Capstone”走向“生产系统”还需要补的部分。
