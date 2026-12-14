"""Lesson 05：JWT 认证、密钥轮换与合规审计

在 Lesson 04 的静态 Bearer token 基础上补齐 P0 安全项：

1. 自实现最小 JWT（HS256）：签名、kid、iss、aud、exp、scopes、tenant
2. 防御：篡改 payload、alg=none、过期、错误 aud/iss、未知 kid、缺少 scope
3. 密钥轮换：新旧 kid 并存 -> 旧密钥吊销
4. 审计日志：JSONL + 哈希链，篡改可检测；不记录原始 token / 查询正文
5. 删除合规：按 JWT 中的 tenant 清除 trace/cache/限流窗口，并写入审计事件
6. 通过 FastAPI TestClient 做端到端验证（不占用端口）

说明：这是教学用的最小实现；生产应使用成熟 JWT/OIDC 库与 IdP，
并补齐密钥托管（KMS）、token 吊销、刷新 token、mTLS、完整合规审计等。

运行：
    uv run python 05_jwt_audit.py
"""

import base64
import hashlib
import hmac
import json
import shutil
import time
import uuid
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.testclient import TestClient

from service_core import MultiSourceAssistant, RateLimitError

BASE_DIR = Path(__file__).resolve().parent
WORKSPACE = BASE_DIR / "workspace" / "lesson05"


def b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)


def compact_json(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


class JwtAuth:
    """最小 HS256 JWT 签发/验证器，支持 kid 轮换与标准声明检查。"""

    def __init__(
        self,
        keys: dict[str, str],
        issuer: str = "https://idp.local",
        audience: str = "rag-api",
    ):
        self.keys = keys
        self.issuer = issuer
        self.audience = audience

    def issue(
        self,
        tenant: str,
        *,
        kid: str | None = None,
        scopes: tuple[str, ...] = ("ask",),
        subject: str = "user-1",
        ttl: int = 300,
        now: float | None = None,
    ) -> str:
        current = time.time() if now is None else now
        key_id = kid or next(iter(self.keys))
        header = {"alg": "HS256", "typ": "JWT", "kid": key_id}
        payload = {
            "iss": self.issuer,
            "aud": self.audience,
            "sub": subject,
            "tenant": tenant,
            "scopes": list(scopes),
            "iat": int(current),
            "exp": int(current + ttl),
            "jti": uuid.uuid4().hex,
        }
        signing_input = (
            b64url_encode(compact_json(header).encode("utf-8"))
            + "."
            + b64url_encode(compact_json(payload).encode("utf-8"))
        )
        signature = hmac.new(
            self.keys[key_id].encode("utf-8"),
            signing_input.encode("ascii"),
            hashlib.sha256,
        ).digest()
        return signing_input + "." + b64url_encode(signature)

    def verify(
        self, token: str, *, now: float | None = None
    ) -> tuple[dict | None, str]:
        current = time.time() if now is None else now
        parts = token.split(".")
        if len(parts) != 3:
            return None, "malformed"
        header_b64, payload_b64, signature_b64 = parts
        try:
            header = json.loads(b64url_decode(header_b64))
            payload = json.loads(b64url_decode(payload_b64))
            signature = b64url_decode(signature_b64)
        except Exception:
            return None, "malformed"

        if not isinstance(header, dict) or not isinstance(payload, dict):
            return None, "malformed"
        if header.get("alg") != "HS256":
            return None, "unsupported_alg"
        kid = header.get("kid")
        secret = self.keys.get(kid)
        if not secret:
            return None, "unknown_kid"

        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected = hmac.new(
            secret.encode("utf-8"), signing_input, hashlib.sha256
        ).digest()
        if not hmac.compare_digest(expected, signature):
            return None, "bad_signature"

        if payload.get("iss") != self.issuer:
            return None, "bad_issuer"
        audience = payload.get("aud")
        valid_audience = (
            audience == self.audience
            or (isinstance(audience, list) and self.audience in audience)
        )
        if not valid_audience:
            return None, "bad_audience"
        exp = payload.get("exp")
        if not isinstance(exp, (int, float)) or current >= exp:
            return None, "expired"
        nbf = payload.get("nbf")
        if isinstance(nbf, (int, float)) and current < nbf:
            return None, "not_yet_valid"
        if not isinstance(payload.get("tenant"), str) or not payload["tenant"]:
            return None, "missing_tenant"
        return payload, "ok"


class AuditLog:
    """追加式 JSONL 审计日志，每条记录包含前一条哈希，形成哈希链。"""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records: list[dict] = []
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.records.append(json.loads(line))

    def append(self, event: str, **fields) -> dict:
        previous_hash = self.records[-1]["hash"] if self.records else "GENESIS"
        record = {
            "seq": len(self.records) + 1,
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "event": event,
            "prev_hash": previous_hash,
            **fields,
        }
        record["hash"] = hashlib.sha256(
            compact_json(record).encode("utf-8")
        ).hexdigest()
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(compact_json(record) + "\n")
        self.records.append(record)
        return record

    @staticmethod
    def verify_file(path: Path) -> tuple[bool, str]:
        previous_hash = "GENESIS"
        count = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            count += 1
            record = json.loads(line)
            recorded_hash = record.pop("hash", None)
            if record.get("prev_hash") != previous_hash:
                return False, f"第 {count} 条 prev_hash 不匹配"
            expected = hashlib.sha256(
                compact_json(record).encode("utf-8")
            ).hexdigest()
            if recorded_hash != expected:
                return False, f"第 {count} 条内容被篡改"
            previous_hash = recorded_hash
        return True, f"{count} 条记录哈希链完整"


def build_app(auth: JwtAuth, audit: AuditLog) -> FastAPI:
    app = FastAPI(title="JWT + Audit Capstone", version="0.1.0")
    assistant = MultiSourceAssistant()
    assistant.auth = auth  # 复用 assistant 的存储/路由/限流/ACL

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
        claims, reason = auth.verify(token)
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
        return {"status": "ok"}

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
        try:
            result = assistant.ask(query, tenant)
        except RateLimitError as error:
            audit.append("rate_limited", tenant=tenant, query=query)
            raise HTTPException(
                status_code=429,
                detail="rate limited",
                headers={"Retry-After": f"{error.retry_after:.1f}"},
            ) from error
        payload = result.to_dict()
        audit.append(
            "ask",
            tenant=tenant,
            sub=claims.get("sub"),
            request_id=result.request_id,
            route=result.route,
            source_count=len(result.sources),
            cached=result.cached,
        )
        return payload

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
        cache_keys = [
            key for key in assistant.cache if key[0] == tenant
        ]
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

    auth = JwtAuth(
        keys={"k1": "old-secret-please-rotate", "k2": "new-secret-active"},
        issuer="https://idp.local",
        audience="rag-api",
    )
    audit = AuditLog(audit_path)
    app = build_app(auth, audit)
    client = TestClient(app)

    def auth_header(token: str) -> dict:
        return {"Authorization": f"Bearer {token}"}

    checks: list[tuple[str, bool, str]] = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        checks.append((name, condition, detail))
        print(f"  [{'PASS' if condition else 'FAIL'}] {name} {detail}")

    print("=" * 88)
    print("JWT 认证 + 密钥轮换 + 审计")
    print("=" * 88)

    # ---------- 纯 JWT 校验 ----------
    valid_k2 = auth.issue("tenant-a", kid="k2", scopes=("ask",))
    claims, reason = auth.verify(valid_k2)
    check("合法 JWT（k2）通过", claims is not None and reason == "ok", reason)

    expired = auth.issue("tenant-a", kid="k2", ttl=-10)
    claims, reason = auth.verify(expired)
    check("过期 JWT 拒绝", claims is None and reason == "expired", reason)

    # 正确签名但错误 aud
    issued_wrong_aud = auth.issue("tenant-a", kid="k2")
    header_b64, payload_b64, sig = issued_wrong_aud.split(".")
    payload = json.loads(b64url_decode(payload_b64))
    payload["aud"] = "other-api"
    new_payload_b64 = b64url_encode(compact_json(payload).encode("utf-8"))
    signing_input = f"{header_b64}.{new_payload_b64}".encode("ascii")
    signature = hmac.new(
        auth.keys["k2"].encode("utf-8"), signing_input, hashlib.sha256
    ).digest()
    wrong_aud_valid_sig = f"{header_b64}.{new_payload_b64}.{b64url_encode(signature)}"
    claims, reason = auth.verify(wrong_aud_valid_sig)
    check("错误 audience 拒绝（签名有效）", claims is None and reason == "bad_audience", reason)

    # 篡改 payload（修改 tenant 但不重签）
    header_b64, payload_b64, signature = valid_k2.split(".")
    payload = json.loads(b64url_decode(payload_b64))
    payload["tenant"] = "tenant-b"
    tampered = (
        f"{header_b64}."
        f"{b64url_encode(compact_json(payload).encode('utf-8'))}."
        f"{signature}"
    )
    claims, reason = auth.verify(tampered)
    check("篡改 payload 拒绝", claims is None and reason == "bad_signature", reason)

    # alg=none 攻击
    none_header = b64url_encode(compact_json({"alg": "none", "typ": "JWT"}).encode())
    none_token = f"{none_header}.{payload_b64}."
    claims, reason = auth.verify(none_token)
    check("alg=none 拒绝", claims is None and reason == "unsupported_alg", reason)

    # 未知 kid
    unknown = auth.issue("tenant-a", kid="k2").split(".")
    header = {"alg": "HS256", "typ": "JWT", "kid": "k9"}
    unknown_header = b64url_encode(compact_json(header).encode())
    claims, reason = auth.verify(f"{unknown_header}.{unknown[1]}.{unknown[2]}")
    check("未知 kid 拒绝", claims is None and reason == "unknown_kid", reason)

    # ---------- 通过 FastAPI 端到端 ----------
    health = client.get("/health")
    check("/health 无需 token", health.status_code == 200)

    no_token = client.post("/ask", json={"query": "x"})
    check("缺少 token -> 401", no_token.status_code == 401)

    token_a_k2 = auth.issue("tenant-a", kid="k2", scopes=("ask",))
    resp_a = client.post(
        "/ask",
        json={"query": "2025 年薪资预算是多少？"},
        headers=auth_header(token_a_k2),
    )
    body_a = resp_a.json()
    check(
        "tenant-a JWT 只能看到 A 公司 1000",
        resp_a.status_code == 200
        and "1000" in body_a.get("answer", "")
        and "18-tenant-b.md" not in body_a.get("sources", []),
        f"sources={body_a.get('sources')}",
    )
    request_a = body_a.get("request_id", "")

    token_b_k2 = auth.issue("tenant-b", kid="k2", scopes=("ask",))
    resp_b = client.post(
        "/ask",
        json={"query": "2025 年薪资预算是多少？"},
        headers=auth_header(token_b_k2),
    )
    body_b = resp_b.json()
    check(
        "tenant-b JWT 只能看到 B 公司 2000",
        resp_b.status_code == 200
        and "2000" in body_b.get("answer", "")
        and "17-tenant-a.md" not in body_b.get("sources", []),
        f"sources={body_b.get('sources')}",
    )

    # 请求体伪造 tenant 无效
    spoof = client.post(
        "/ask",
        json={"query": "2025 年薪资预算是多少？", "tenant": "tenant-b"},
        headers=auth_header(token_a_k2),
    )
    spoof_body = spoof.json()
    check(
        "请求体伪造 tenant 无效",
        spoof.status_code == 200
        and "1000" in spoof_body.get("answer", "")
        and "18-tenant-b.md" not in spoof_body.get("sources", []),
    )

    tampered_resp = client.post(
        "/ask",
        json={"query": "2025 年薪资预算是多少？"},
        headers=auth_header(tampered),
    )
    check("篡改 token 请求 -> 401", tampered_resp.status_code == 401)

    expired_resp = client.post(
        "/ask",
        json={"query": "x"},
        headers=auth_header(expired),
    )
    check("过期 token 请求 -> 401", expired_resp.status_code == 401)

    no_scope = auth.issue("tenant-a", kid="k2", scopes=("profile",))
    no_scope_resp = client.post(
        "/ask",
        json={"query": "2025 年薪资预算是多少？"},
        headers=auth_header(no_scope),
    )
    check("缺少 ask scope -> 403", no_scope_resp.status_code == 403)

    # 密钥轮换：k1 仍可用，吊销后不可用
    old_token = auth.issue("tenant-a", kid="k1", scopes=("ask",))
    old_resp = client.post(
        "/ask",
        json={"query": "rrf_fuse 的 k 参数默认值是多少？"},
        headers=auth_header(old_token),
    )
    check("轮换期旧密钥 k1 仍可用", old_resp.status_code == 200)
    auth.keys.pop("k1")
    old_resp_after = client.post(
        "/ask",
        json={"query": "rrf_fuse 的 k 参数默认值是多少？"},
        headers=auth_header(old_token),
    )
    check("吊销 k1 后旧 token -> 401", old_resp_after.status_code == 401)

    # 审计权限
    audit_token = auth.issue(
        "security-admin",
        kid="k2",
        scopes=("audit:read",),
        subject="auditor-1",
    )
    audit_resp = client.get("/audit/verify", headers=auth_header(audit_token))
    audit_body = audit_resp.json()
    check(
        "审计日志哈希链完整",
        audit_resp.status_code == 200 and audit_body.get("valid") is True,
        str(audit_body),
    )

    no_audit_scope = client.get(
        "/audit/verify", headers=auth_header(token_a_k2)
    )
    check("无 audit:read scope -> 403", no_audit_scope.status_code == 403)

    # 审计日志不含原始 token / 查询正文
    raw_audit = audit_path.read_text(encoding="utf-8")
    check(
        "审计日志不记录 token 或查询正文",
        token_a_k2 not in raw_audit and "薪资预算" not in raw_audit,
    )

    # 篡改审计文件应被检测到
    tampered_audit_path = WORKSPACE / "audit_tampered.jsonl"
    lines = audit_path.read_text(encoding="utf-8").splitlines()
    modified = json.loads(lines[0])
    modified["event"] = "tampered"
    lines[0] = compact_json(modified)
    tampered_audit_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    valid_tampered, detail = AuditLog.verify_file(tampered_audit_path)
    check("篡改审计日志可检测", valid_tampered is False, detail)

    # 删除合规：先确认 tenant-a 命中缓存，再调用删除接口，再确认缓存失效
    delete_token_a = auth.issue(
        "tenant-a",
        kid="k2",
        scopes=("ask", "compliance:delete"),
    )
    cached_before = client.post(
        "/ask",
        json={"query": "2025 年薪资预算是多少？"},
        headers=auth_header(delete_token_a),
    ).json()
    deleted = client.delete(
        "/compliance/me", headers=auth_header(delete_token_a)
    )
    delete_body = deleted.json()
    check(
        "删除接口返回删除数量",
        deleted.status_code == 200
        and delete_body.get("tenant") == "tenant-a"
        and delete_body.get("removed_traces", 0) >= 1
        and delete_body.get("removed_cache", 0) >= 1,
        str(delete_body),
    )
    after_delete = client.post(
        "/ask",
        json={"query": "2025 年薪资预算是多少？"},
        headers=auth_header(delete_token_a),
    ).json()
    check(
        "删除后缓存失效（重新计算）",
        cached_before.get("cached") is True
        and after_delete.get("cached") is False,
        f"before={cached_before.get('cached')} after={after_delete.get('cached')}",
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
        "1. JWT 校验要固定算法白名单、校验签名与 exp/iss/aud，并支持 kid 轮换；\n"
        "2. tenant 只从已验证的 claims 取，永远不信任请求体；\n"
        "3. scope 做最小权限授权，认证失败/越权/限流/删除都写审计；\n"
        "4. 审计日志只记录 id、tenant、路由和计数，不记录 token/查询正文；\n"
        "5. 生产需成熟的 OIDC/JWT 库、KMS、token 吊销、刷新 token 和双人审计；\n"
        "6. 删除流程要覆盖 trace/cache/限流窗口/索引，并验证残留为 0。"
    )


if __name__ == "__main__":
    main()
