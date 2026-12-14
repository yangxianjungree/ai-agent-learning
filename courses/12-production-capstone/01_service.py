"""Lesson 01：把多源 Capstone 做成 FastAPI 服务

端点：
- GET  /health          健康检查
- POST /ask             提问（query + tenant）
- GET  /traces/{id}     按 request_id 查 trace
- GET  /stats           请求量、缓存命中、延迟、路由分布

特性：
- 规则路由：docs / code / table / image
- ACL：tenant-a / tenant-b 只能看到自己的私有文档
- 缓存：同一租户同一问题命中缓存
- 限流：每租户每分钟 30 次
- 注入防御：检索文档标记为不可信数据

运行：
    uv run python 01_service.py
    # 另开终端
    curl -s localhost:8011/health
    curl -s -X POST localhost:8011/ask \
      -H 'Content-Type: application/json' \
      -d '{"query":"混合检索里的 RRF 怎么计算？","tenant":"public"}'
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from domain_utils import MODEL
from service_core import MultiSourceAssistant, RateLimitError

PORT = 8011

app = FastAPI(title="Multi-source RAG Capstone", version="0.1.0")
assistant = MultiSourceAssistant()


class AskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    tenant: str = Field(default="public", min_length=1, max_length=64)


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


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> dict:
    try:
        result = assistant.ask(request.query, request.tenant)
    except RateLimitError as error:
        raise HTTPException(
            status_code=429,
            detail="rate limited",
            headers={"Retry-After": f"{error.retry_after:.1f}"},
        ) from error
    return result.to_dict()


@app.get("/traces/{request_id}")
def get_trace(request_id: str) -> dict:
    record = assistant.traces.get(request_id)
    if record is None:
        raise HTTPException(status_code=404, detail="trace not found")
    return record


@app.get("/stats")
def stats() -> dict:
    return {
        **assistant.traces.stats(),
        "cache_size": len(assistant.cache),
        "config": {
            "top_k": assistant.config.top_k,
            "similarity_threshold": assistant.config.similarity_threshold,
            "rate_limit_per_minute": assistant.config.rate_limit_per_minute,
        },
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=PORT)
