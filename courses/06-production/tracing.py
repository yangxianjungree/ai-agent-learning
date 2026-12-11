"""最小可观测性实现：Trace / Span / JSONL 持久化。

一条 trace 代表一次完整任务；每个模型调用、工具调用是一个 span。
span 记录：名称、属性（模型、token、工具名等）、耗时、状态、错误信息。

生产环境通常用 OpenTelemetry + 后端（Jaeger/Tempo 等）；
本模块把同样的数据结构手写一遍，便于理解追踪的最小要素。
"""

import json
import time
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

LOG_DIR = Path(__file__).resolve().parent / "logs"
TRACE_LOG = LOG_DIR / "traces.jsonl"


class Tracer:
    def __init__(self, name: str) -> None:
        self.name = name
        self.trace_id = uuid.uuid4().hex[:12]
        self.spans: list[dict[str, Any]] = []
        self.started_at = time.perf_counter()
        self.record: dict[str, Any] | None = None

    @contextmanager
    def span(self, name: str, **attrs: Any):
        start = time.perf_counter()
        span: dict[str, Any] = {"name": name, "attrs": attrs}
        try:
            yield span
            span.setdefault("status", "ok")
        except Exception as exc:  # noqa: BLE001 - 记录后继续抛出
            span["status"] = "error"
            span["error"] = str(exc)
            raise
        finally:
            span["duration_ms"] = round((time.perf_counter() - start) * 1000, 2)
            self.spans.append(span)

    def totals(self) -> dict[str, Any]:
        model_calls = tool_calls = 0
        prompt_tokens = completion_tokens = 0
        errors = 0
        for span in self.spans:
            attrs = span.get("attrs", {})
            if span["name"] == "llm.call":
                model_calls += 1
                prompt_tokens += int(attrs.get("prompt_tokens") or 0)
                completion_tokens += int(attrs.get("completion_tokens") or 0)
            elif span["name"] == "tool.call":
                tool_calls += 1
            if span.get("status") == "error":
                errors += 1
        return {
            "model_calls": model_calls,
            "tool_calls": tool_calls,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "errors": errors,
        }

    def finish(self, output: str = "") -> dict[str, Any]:
        record = {
            "trace_id": self.trace_id,
            "name": self.name,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "total_ms": round((time.perf_counter() - self.started_at) * 1000, 2),
            "totals": self.totals(),
            "output_preview": output[:300],
            "spans": self.spans,
        }
        self.record = record
        LOG_DIR.mkdir(exist_ok=True)
        with TRACE_LOG.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record


def print_spans(tracer: Tracer) -> None:
    print(f"\n{'SPAN':<28} {'STATUS':<7} {'MS':>8}  DETAIL")
    print("-" * 90)
    for span in tracer.spans:
        attrs = span.get("attrs", {})
        detail_parts = []
        if "tool" in attrs:
            detail_parts.append(f"tool={attrs['tool']}")
        if "prompt_tokens" in attrs:
            detail_parts.append(
                f"tokens={attrs.get('prompt_tokens')}+{attrs.get('completion_tokens', 0)}"
            )
        if "result_preview" in attrs:
            detail_parts.append(f"result={attrs['result_preview'][:40]!r}")
        if "tool_error" in attrs:
            detail_parts.append(f"tool_error={attrs['tool_error'][:50]!r}")
        if span.get("error"):
            detail_parts.append(f"error={span['error'][:50]!r}")
        print(
            f"{span['name']:<28} {span.get('status', 'ok'):<7} "
            f"{span.get('duration_ms', 0):>8.1f}  {' '.join(detail_parts)}"
        )
