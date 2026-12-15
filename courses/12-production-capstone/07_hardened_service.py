"""Lesson 07：把安全能力整合进主服务

把前面独立演示的能力组合成一个加固版 FastAPI 服务（TestClient 验证，不占端口）：
- OIDC 风格 RS256 + JWKS 校验（复用 Lesson 06）
- scope 授权（ask / audit:read / compliance:delete）
- 租户隔离 ACL、缓存、限流、trace/stats（复用 service_core）
- PII 脱敏：进服务前脱敏查询，返回前再脱敏答案
- 审计哈希链：记录 auth/ask/denial/deletion，不记录原始 token / 查询正文 / PII
- 删除合规：按 tenant 清理 trace / cache / 限流窗口，并保留删除审计事件

说明：仍使用内存存储与本地模拟 IdP；生产需接真实 OIDC IdP、KMS、
持久化 trace/审计、Redis/数据库，以及完整的合规流程。

运行：
    uv run python 07_hardened_service.py
"""

import importlib.util
import json
import re
import shutil
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.testclient import TestClient

from service_core import MultiSourceAssistant, RateLimitError

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE = BASE_DIR / "workspace" / "lesson07"

PII_PATTERNS = {
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "id_card": re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"),
    "api_key": re.compile(r"sk-[A-Za-z0-9]{10,}"),
    "phone": re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
}
PII_REPLACEMENTS = {
    "email": "[EMAIL]",
    "id_card": "[ID_CARD]",
    "api_key": "[API_KEY]",
    "phone": "[PHONE]",
}


def load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, BASE_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


lesson05 = load_module("jwt_audit05", "05_jwt_audit.py")
lesson06 = load_module("oidc_jwks06", "06_oidc_jwks.py")
AuditLog = lesson05.AuditLog


def redact_pii(text: str) -> tuple[str, dict[str, int]]:
    counts = {
        name: len(pattern.findall(text))
        for name, pattern in PII_PATTERNS.items()
    }
    redacted = text
    for name, pattern in PII_PATTERNS.items():
        redacted = pattern.sub(PII_REPLACEMENTS[name], redacted)
    return redacted, counts


def build_hardened_app(issuer, verifier, audit):
    app = FastAPI(title="Hardened RAG Capstone", version="0.1.0")
    assistant = MultiSourceAssistant()

    def current_claims(
        authorization: str | None = Header(default=None),
    ) -> dict:
        if not authorization or not authorization.lower().startswith("bearer "):
            audit.append("auth_failed", reason="missing_token")
            raise HTTPException(
                status_code=401,
                detail="missing bearer token",
                headers={"WWW-Authenticate": "Bearer"},
            )
        token = authorization.split(" ", 1)[1].strip()
        claims, reason = verifier.verify(token)
        if claims is None:
            audit.append("auth_failed", reason=reason)
            raise HTTPException(
                status_code=401,
                detail=f"invalid token: {reason}",
                headers={"WWW-Authenticate": "Bearer"},
            )
        audit.append(
            "auth_ok",
            tenant=claims["tenant"],
            sub=claims.get("sub"),
            jti=claims.get("jti"),
        )
        return claims

    def require_scope(claims: dict, scope: str) -> None:
        scopes = claims.get("scopes") or []
        if scope not in scopes:
            audit.append(
                "authz_denied",
                tenant=claims["tenant"],
                sub=claims.get("sub"),
                required_scope=scope,
            )
            raise HTTPException(status_code=403, detail=f"missing scope: {scope}")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "hardened": True}

    @app.post("/ask")
    def ask(
        body: dict,
        claims: dict = Depends(current_claims),
    ) -> dict:
        require_scope(claims, "ask")
        query = str(body.get("query", "")).strip()
        if not query:
            raise HTTPException(status_code=422, detail="query is required")
        tenant = claims["tenant"]
        redacted_query, query_hits = redact_pii(query)
        try:
            result = assistant.ask(redacted_query, tenant)
        except RateLimitError as error:
            audit.append(
                "rate_limited",
                tenant=tenant,
                request_id=None,
                pii_redactions=sum(query_hits.values()),
            )
            raise HTTPException(
                status_code=429,
                detail="rate limited",
                headers={"Retry-After": f"{error.retry_after:.1f}"},
            ) from error

        answer, answer_hits = redact_pii(result.answer)
        payload = result.to_dict()
        payload["answer"] = answer
        payload["redactions"] = sum(query_hits.values()) + sum(answer_hits.values())
        audit.append(
            "ask",
            tenant=tenant,
            sub=claims.get("sub"),
            request_id=result.request_id,
            route=result.route,
            source_count=len(result.sources),
            cached=result.cached,
            pii_redactions=payload["redactions"],
        )
        return payload

    @app.get("/traces/{request_id}")
    def get_trace(
        request_id: str,
        claims: dict = Depends(current_claims),
    ) -> dict:
        require_scope(claims, "ask")
        record = assistant.traces.get(request_id)
        if record is None or record.get("tenant") != claims["tenant"]:
            raise HTTPException(status_code=404, detail="trace not found")
        if "query" in record:
            record = {**record, "query": redact_pii(record["query"])[0]}
        return record

    @app.get("/stats")
    def stats(claims: dict = Depends(current_claims)) -> dict:
        require_scope(claims, "ask")
        tenant = claims["tenant"]
        cache_size = sum(
            1 for cache_key in assistant.cache if cache_key[0] == tenant
        )
        return {
            **assistant.traces.stats(tenant=tenant),
            "tenant": tenant,
            "cache_size": cache_size,
        }

    @app.get("/audit/verify")
    def audit_verify(claims: dict = Depends(current_claims)) -> dict:
        require_scope(claims, "audit:read")
        valid, detail = AuditLog.verify_file(audit.path)
        return {"valid": valid, "detail": detail}

    @app.delete("/compliance/me")
    def delete_my_data(claims: dict = Depends(current_claims)) -> dict:
        require_scope(claims, "compliance:delete")
        tenant = claims["tenant"]
        removed_traces = sum(
            1
            for record in assistant.traces.records
            if record.get("tenant") == tenant
        )
        assistant.traces.records = [
            record
            for record in assistant.traces.records
            if record.get("tenant") != tenant
        ]
        cache_keys = [key for key in assistant.cache if key[0] == tenant]
        for key in cache_keys:
            assistant.cache.pop(key, None)
        assistant.limiter.windows.pop(tenant, None)
        audit.append(
            "deletion_completed",
            tenant=tenant,
            sub=claims.get("sub"),
            removed_traces=removed_traces,
            removed_cache=len(cache_keys),
            request_id=None,
        )
        return {
            "tenant": tenant,
            "removed_traces": removed_traces,
            "removed_cache": len(cache_keys),
        }

    return app


def main() -> None:
    if WORKSPACE.exists():
        shutil.rmtree(WORKSPACE)
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    audit_path = WORKSPACE / "audit.jsonl"

    issuer = lesson06.OidcIssuer("https://idp.local", "rag-api")
    verifier = lesson06.OidcVerifier(
        issuer.discovery(),
        issuer.jwks_provider,
        audience="rag-api",
        issuer="https://idp.local",
    )
    audit = AuditLog(audit_path)
    app = build_hardened_app(issuer, verifier, audit)
    client = TestClient(app)

    def auth(token: str) -> dict:
        return {"Authorization": f"Bearer {token}"}

    checks: list[tuple[str, bool, str]] = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        checks.append((name, condition, detail))
        print(f"  [{'PASS' if condition else 'FAIL'}] {name} {detail}")

    print("=" * 88)
    print("加固版主服务（OIDC + 审计 + PII + 删除）")
    print("=" * 88)

    check("GET /health 无需认证", client.get("/health").status_code == 200)
    check(
        "缺少 token -> 401",
        client.post("/ask", json={"query": "x"}).status_code == 401,
    )

    token_a = issuer.sign(
        "tenant-a",
        scopes=("ask", "compliance:delete"),
        subject="alice",
    )
    token_b = issuer.sign("tenant-b", scopes=("ask",), subject="bob")
    expired = issuer.sign("tenant-a", scopes=("ask",), ttl=-10)
    check(
        "过期 token -> 401",
        client.post(
            "/ask",
            json={"query": "x"},
            headers=auth(expired),
        ).status_code
        == 401,
    )

    no_scope = issuer.sign("tenant-a", scopes=("profile",))
    check(
        "缺少 ask scope -> 403",
        client.post(
            "/ask",
            json={"query": "x"},
            headers=auth(no_scope),
        ).status_code
        == 403,
    )

    spam = "我的邮箱 alice@example.com，电话 13800138000，"
    spam += "身份证 110101199003071234，API key sk-abcdef1234567890。"
    response_a = client.post(
        "/ask",
        json={"query": spam + "2025 年薪资预算是多少？"},
        headers=auth(token_a),
    )
    body_a = response_a.json()
    answer_a = body_a.get("answer", "")
    check(
        "tenant-a 只能看到 A 公司 1000",
        response_a.status_code == 200
        and "1000" in answer_a
        and "18-tenant-b.md" not in body_a.get("sources", []),
        f"route={body_a.get('route')} sources={body_a.get('sources')}",
    )
    check(
        "回答已做 PII 脱敏",
        not any(
            value in answer_a
            for value in (
                "alice@example.com",
                "13800138000",
                "110101199003071234",
                "sk-abcdef1234567890",
            )
        )
        and body_a.get("redactions", 0) >= 4,
        f"redactions={body_a.get('redactions')}",
    )
    request_a = body_a.get("request_id", "")
    trace_a = client.get(
        f"/traces/{request_a}", headers=auth(token_a)
    )
    trace_body = trace_a.json()
    check(
        "trace 中查询已脱敏",
        trace_a.status_code == 200
        and "[EMAIL]" in trace_body.get("query", "")
        and "alice@example.com" not in json.dumps(trace_body, ensure_ascii=False),
    )

    # 相同脱敏后查询命中缓存（换一个邮箱也能命中）
    response_a2 = client.post(
        "/ask",
        json={"query": spam.replace("alice@example.com", "bob@example.com") + "2025 年薪资预算是多少？"},
        headers=auth(token_a),
    )
    check(
        "PII 脱敏后相同查询命中缓存",
        response_a2.json().get("cached") is True,
        f"cached={response_a2.json().get('cached')}",
    )

    response_b = client.post(
        "/ask",
        json={"query": "2025 年薪资预算是多少？"},
        headers=auth(token_b),
    )
    body_b = response_b.json()
    check(
        "tenant-b 只能看到 B 公司 2000",
        response_b.status_code == 200
        and "2000" in body_b.get("answer", "")
        and "17-tenant-a.md" not in body_b.get("sources", []),
        f"sources={body_b.get('sources')}",
    )

    cross_trace = client.get(
        f"/traces/{request_a}", headers=auth(token_b)
    )
    check("跨租户查 trace -> 404", cross_trace.status_code == 404)

    audit_token = issuer.sign(
        "security-admin",
        scopes=("audit:read",),
        subject="auditor",
    )
    audit_resp = client.get("/audit/verify", headers=auth(audit_token))
    check(
        "审计哈希链完整",
        audit_resp.status_code == 200
        and audit_resp.json().get("valid") is True,
        str(audit_resp.json()),
    )
    check(
        "无 audit:read scope -> 403",
        client.get("/audit/verify", headers=auth(token_a)).status_code == 403,
    )

    audit_text = audit_path.read_text(encoding="utf-8")
    check(
        "审计日志不含 token / 查询正文 / PII",
        token_a not in audit_text
        and "薪资预算" not in audit_text
        and "alice@example.com" not in audit_text
        and "13800138000" not in audit_text
        and "sk-abcdef1234567890" not in audit_text,
    )

    # 篡改审计文件可检测
    tampered_path = WORKSPACE / "audit_tampered.jsonl"
    lines = audit_path.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    first["event"] = "tampered"
    lines[0] = lesson05.compact_json(first)
    tampered_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    valid_tampered, detail = AuditLog.verify_file(tampered_path)
    check("篡改审计日志可检测", valid_tampered is False, detail)

    # 删除合规
    deleted = client.delete("/compliance/me", headers=auth(token_a))
    delete_body = deleted.json()
    check(
        "删除接口清理 trace/cache",
        deleted.status_code == 200
        and delete_body.get("removed_traces", 0) >= 1
        and delete_body.get("removed_cache", 0) >= 1,
        str(delete_body),
    )
    trace_after = client.get(
        f"/traces/{request_a}", headers=auth(token_a)
    )
    check("删除后旧 trace -> 404", trace_after.status_code == 404)
    response_after = client.post(
        "/ask",
        json={"query": "2025 年薪资预算是多少？"},
        headers=auth(token_a),
    ).json()
    check(
        "删除后缓存失效",
        response_after.get("cached") is False,
        f"cached={response_after.get('cached')}",
    )
    response_b2 = client.post(
        "/ask",
        json={"query": "2025 年薪资预算是多少？"},
        headers=auth(token_b),
    )
    check(
        "删除 tenant-a 不影响 tenant-b 缓存",
        response_b2.json().get("cached") is True,
    )
    check(
        "删除后审计仍完整",
        AuditLog.verify_file(audit_path)[0] is True,
    )

    failed = [name for name, passed, _ in checks if not passed]
    print("\n" + "=" * 88)
    print(f"结果：{len(checks) - len(failed)}/{len(checks)} PASS")
    print(f"审计记录：{len(audit.records)} 条，文件：{audit_path}")
    if failed:
        print("失败项：", failed)
        raise SystemExit(1)

    print(
        "\n说明：\n"
        "1. 主服务已组合 RS256/JWKS、scope、租户 ACL、缓存/限流、审计、PII、删除；\n"
        "2. 查询进服务前脱敏，避免 PII 进入缓存 key、trace 和审计；\n"
        "3. 答案出服务前再次脱敏，作为纵深防御；\n"
        "4. 审计只记录 id/tenant/route/计数，哈希链可检测篡改；\n"
        "5. 生产仍需真实 IdP/KMS、持久化存储、Redis 限流、完整合规与备份策略。"
    )


if __name__ == "__main__":
    main()
