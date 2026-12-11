"""Lesson 05：把 Agent 包成 HTTP 服务

FastAPI 提供：
- GET  /health            健康检查
- POST /ask               运行 Agent，返回答案 + trace_id + 用量
- GET  /traces/{trace_id} 查询一次任务的完整 trace
- GET  /stats             内存中的请求统计

同时演示：
- 简单的按 IP 限流（内存版）
- 并发上限（信号量）
- trace 落盘与内存索引

启动：
    uv run python 05_http_service.py
然后：
    curl http://127.0.0.1:8000/health
    curl -X POST http://127.0.0.1:8000/ask \
      -H 'Content-Type: application/json' \
      -d '{"question":"现在北京时间几点？距离明天 0 点还有多少分钟？"}'
"""

import threading
import time
from collections import defaultdict, deque

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from agent_core import MODEL, run_agent
from tracing import Tracer

app = FastAPI(title="Course 06 Agent Service")

TRACES: dict[str, dict] = {}
TRACE_LOCK = threading.Lock()

CONCURRENCY = threading.Semaphore(2)
RATE_LIMIT_PER_MINUTE = 5
RATE_LOCK = threading.Lock()
RATE_BUCKETS: dict[str, deque] = defaultdict(deque)


class AskRequest(BaseModel):
    question: str


def check_rate_limit(key: str) -> None:
    now = time.time()
    with RATE_LOCK:
        bucket = RATE_BUCKETS[key]
        while bucket and now - bucket[0] > 60:
            bucket.popleft()
        if len(bucket) >= RATE_LIMIT_PER_MINUTE:
            raise HTTPException(status_code=429, detail="rate limit exceeded")
        bucket.append(now)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": MODEL}


@app.post("/ask")
def ask(payload: AskRequest, request: Request) -> dict:
    client_key = request.client.host if request.client else "local"
    check_rate_limit(client_key)

    if not CONCURRENCY.acquire(blocking=False):
        raise HTTPException(status_code=503, detail="server busy")

    try:
        tracer = Tracer("http-ask")
        answer = run_agent(payload.question, tracer)
        record = tracer.record or {}
        with TRACE_LOCK:
            TRACES[tracer.trace_id] = record
        return {
            "answer": answer,
            "trace_id": tracer.trace_id,
            "totals": record.get("totals", {}),
        }
    finally:
        CONCURRENCY.release()


@app.get("/traces/{trace_id}")
def get_trace(trace_id: str) -> dict:
    with TRACE_LOCK:
        record = TRACES.get(trace_id)
    if record is None:
        raise HTTPException(status_code=404, detail="trace not found")
    return record


@app.get("/stats")
def stats() -> dict:
    with TRACE_LOCK:
        records = list(TRACES.values())
    totals = [record.get("totals", {}) for record in records]
    return {
        "requests": len(records),
        "errors": sum(item.get("errors", 0) for item in totals),
        "model_calls": sum(item.get("model_calls", 0) for item in totals),
        "total_tokens": sum(item.get("total_tokens", 0) for item in totals),
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
