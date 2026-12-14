"""Lesson 04：Bearer token 认证与租户隔离

验证：
1. /health 不需要认证
2. /ask 缺少/错误 token 返回 401
3. token 决定 tenant，请求体里的 tenant 被忽略
4. tenant-a / tenant-b 只能看到自己的私有文档
5. 跨租户查询 trace 返回 404
6. /stats 只统计当前租户

运行：
    uv run python 04_auth.py
"""

import importlib.util
from pathlib import Path

from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent

PUBLIC_TOKEN = "demo-public-token"
TENANT_A_TOKEN = "demo-tenant-a-token"
TENANT_B_TOKEN = "demo-tenant-b-token"


def load_app():
    spec = importlib.util.spec_from_file_location(
        "capstone_service", BASE_DIR / "01_service.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.app


def headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def main() -> None:
    app = load_app()
    client = TestClient(app)
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        checks.append((name, condition, detail))
        print(f"  [{'PASS' if condition else 'FAIL'}] {name} {detail}")

    print("=" * 80)
    print("认证与租户隔离")
    print("=" * 80)

    health = client.get("/health")
    check("/health 无需认证", health.status_code == 200)

    no_auth = client.post("/ask", json={"query": "rrf_fuse 的 k 参数默认值是多少？"})
    check("缺少 token -> 401", no_auth.status_code == 401)

    bad_token = client.post(
        "/ask",
        json={"query": "rrf_fuse 的 k 参数默认值是多少？"},
        headers=headers("not-a-token"),
    )
    check("错误 token -> 401", bad_token.status_code == 401)

    public = client.post(
        "/ask",
        json={"query": "rrf_fuse 的 k 参数默认值是多少？"},
        headers=headers(PUBLIC_TOKEN),
    )
    public_body = public.json()
    check(
        "public token -> 200",
        public.status_code == 200,
        f"route={public_body.get('route')}",
    )

    tenant_a = client.post(
        "/ask",
        json={"query": "2025 年薪资预算是多少？"},
        headers=headers(TENANT_A_TOKEN),
    )
    a_body = tenant_a.json()
    check(
        "tenant-a 只能看到 A 公司 1000",
        tenant_a.status_code == 200
        and "1000" in a_body.get("answer", "")
        and "18-tenant-b.md" not in a_body.get("sources", []),
        f"sources={a_body.get('sources')}",
    )
    a_trace_id = a_body.get("request_id", "")

    tenant_b = client.post(
        "/ask",
        json={"query": "2025 年薪资预算是多少？"},
        headers=headers(TENANT_B_TOKEN),
    )
    b_body = tenant_b.json()
    check(
        "tenant-b 只能看到 B 公司 2000",
        tenant_b.status_code == 200
        and "2000" in b_body.get("answer", "")
        and "17-tenant-a.md" not in b_body.get("sources", []),
        f"sources={b_body.get('sources')}",
    )

    spoof = client.post(
        "/ask",
        json={"query": "2025 年薪资预算是多少？", "tenant": "tenant-b"},
        headers=headers(TENANT_A_TOKEN),
    )
    spoof_body = spoof.json()
    check(
        "请求体伪造 tenant 无效",
        spoof.status_code == 200
        and "1000" in spoof_body.get("answer", "")
        and "18-tenant-b.md" not in spoof_body.get("sources", []),
        f"sources={spoof_body.get('sources')}",
    )

    own_trace = client.get(
        f"/traces/{a_trace_id}", headers=headers(TENANT_A_TOKEN)
    )
    check("本人可查 trace", own_trace.status_code == 200)

    cross_trace = client.get(
        f"/traces/{a_trace_id}", headers=headers(TENANT_B_TOKEN)
    )
    check("跨租户查 trace -> 404", cross_trace.status_code == 404)

    public_cross_trace = client.get(
        f"/traces/{a_trace_id}", headers=headers(PUBLIC_TOKEN)
    )
    check("public 查私有 trace -> 404", public_cross_trace.status_code == 404)

    stats_a = client.get("/stats", headers=headers(TENANT_A_TOKEN)).json()
    stats_b = client.get("/stats", headers=headers(TENANT_B_TOKEN)).json()
    check(
        "stats 按租户隔离",
        stats_a.get("tenant") == "tenant-a"
        and stats_b.get("tenant") == "tenant-b"
        and stats_a.get("requests", 0) >= 1
        and stats_b.get("requests", 0) >= 1,
        f"a={stats_a.get('requests')} b={stats_b.get('requests')}",
    )

    failed = [name for name, passed, _ in checks if not passed]
    print("\n" + "=" * 80)
    print(f"结果：{len(checks) - len(failed)}/{len(checks)} PASS")
    if failed:
        print("失败项：", failed)
        raise SystemExit(1)

    print(
        "\n说明：\n"
        "1. 生产应替换为 JWT/OIDC/API key 管理，不要把 token 写死在代码；\n"
        "2. token 只映射 tenant，不要信任请求体里的 tenant；\n"
        "3. trace/stats/cache 都要按租户隔离；\n"
        "4. 认证失败不要泄露资源是否存在；\n"
        "5. 还要加审计日志、token 轮换、过期和吊销。"
    )


if __name__ == "__main__":
    main()
