"""Lesson 01：把多源 Capstone 做成 FastAPI 服务

端点：
- GET  /health          健康检查
- POST /ask             提问（Bearer token 决定 tenant）
- GET  /traces/{id}     按 request_id 查 trace（仅本人租户）
- GET  /stats           租户级请求量、缓存命中、延迟、路由分布

特性：
- 规则路由：docs / code / table / image
- 认证：Bearer token -> tenant；不接受请求体伪造 tenant
- ACL：tenant-a / tenant-b 只能看到自己的私有文档
- 缓存：同一租户同一问题命中缓存
- 限流：每租户每分钟 30 次
- 注入防御：检索文档标记为不可信数据

运行：
    uv run python 01_service.py
    # 另开终端
    curl -s localhost:8011/health
    curl -s -X POST localhost:8011/ask \
      -H 'Authorization: Bearer demo-public-token' \
      -H 'Content-Type: application/json' \
      -d '{"query":"混合检索里的 RRF 怎么计算？"}'

    其他 demo token：
      tenant-a: demo-tenant-a-token
      tenant-b: demo-tenant-b-token
"""

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from domain_utils import MODEL
from service_core import MultiSourceAssistant, RateLimitError

PORT = 8011

app = FastAPI(title="Multi-source RAG Capstone", version="0.1.0")
assistant = MultiSourceAssistant()


class AskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)


class AskResponse(BaseModel):
    request_id: str
    answer: str
    route: str
    sources: list[str]
    latency_ms: float
    cached: bool
    error: str | None = None
    trace: dict


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model": MODEL,
        "documents": len(assistant.docs.chunks),
        "port": PORT,
    }


def authenticated_tenant(
    authorization: str | None = Header(default=None),
) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(
            status_code=401,
            detail="missing bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = authorization.split(" ", 1)[1].strip()
    tenant = assistant.auth.resolve(token)
    if not tenant:
        raise HTTPException(
            status_code=401,
            detail="invalid token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return tenant


@app.post("/ask", response_model=AskResponse)
def ask(
    request: AskRequest,
    tenant: str = Depends(authenticated_tenant),
) -> dict:
    try:
        result = assistant.ask(request.query, tenant)
    except RateLimitError as error:
        raise HTTPException(
            status_code=429,
            detail="rate limited",
            headers={"Retry-After": f"{error.retry_after:.1f}"},
        ) from error
    return result.to_dict()


@app.get("/traces/{request_id}")
def get_trace(
    request_id: str,
    tenant: str = Depends(authenticated_tenant),
) -> dict:
    record = assistant.traces.get(request_id)
    if record is None or record.get("tenant") != tenant:
        raise HTTPException(status_code=404, detail="trace not found")
    return record


@app.get("/stats")
def stats(tenant: str = Depends(authenticated_tenant)) -> dict:
    cache_size = sum(
        1 for cache_key in assistant.cache if cache_key[0] == tenant
    )
    return {
        **assistant.traces.stats(tenant=tenant),
        "tenant": tenant,
        "cache_size": cache_size,
        "config": {
            "top_k": assistant.config.top_k,
            "similarity_threshold": assistant.config.similarity_threshold,
            "rate_limit_per_minute": assistant.config.rate_limit_per_minute,
        },
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=PORT)
