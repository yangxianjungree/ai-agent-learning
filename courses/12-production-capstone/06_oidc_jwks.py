"""Lesson 06：OIDC 风格 RS256 + JWKS 校验与密钥轮换

Lesson 05 用标准库手写了 HS256 JWT；生产更常见的是：
- 身份提供方（IdP）用 RSA 私钥签 RS256 JWT；
- 通过 OIDC discovery 找到 jwks_uri；
- 资源服务（API）拉取 JWKS 公钥、按 kid 缓存并验证签名；
- 密钥轮换时新旧 kid 并存，吊销后刷新 JWKS 拒绝旧 token。

本课用 PyJWT + cryptography 本地模拟 IdP 和资源服务，
覆盖：discovery、RS256 校验、过期、aud/iss、篡改、算法混淆、
未知 kid、密钥轮换/吊销、scope 与 tenant 校验。

注意：生产应接真实 OIDC IdP，并加入 HTTPS、JWKS 缓存 TTL、
clock skew、token 吊销（introspection/revocation）、刷新 token 等。

运行：
    uv run python 06_oidc_jwks.py
"""

import base64
import hashlib
import json
import time
import uuid
from dataclasses import dataclass

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.utils import base64url_encode


def b64url_uint(value: int) -> str:
    raw = value.to_bytes((value.bit_length() + 7) // 8, "big")
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


@dataclass
class KeyMaterial:
    kid: str
    private_key: object
    public_key: object
    algorithm: str = "RS256"

    def jwk(self) -> dict:
        numbers = self.public_key.public_numbers()
        return {
            "kty": "RSA",
            "use": "sig",
            "alg": self.algorithm,
            "kid": self.kid,
            "n": b64url_uint(numbers.n),
            "e": b64url_uint(numbers.e),
        }


def generate_key() -> KeyMaterial:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = private_key.public_key()
    numbers = public_key.public_numbers()
    thumbprint = hashlib.sha256(
        f"{numbers.n}:{numbers.e}".encode("ascii")
    ).hexdigest()[:10]
    return KeyMaterial(
        kid=f"k-{thumbprint}", private_key=private_key, public_key=public_key
    )


class JWKSProvider:
    """模拟 IdP 的 JWKS 端点：发布公钥，支持轮换与吊销。"""

    def __init__(self) -> None:
        self.published: dict[str, KeyMaterial] = {}

    def publish(self, material: KeyMaterial) -> None:
        self.published[material.kid] = material

    def revoke(self, kid: str) -> None:
        self.published.pop(kid, None)

    def jwks(self) -> dict:
        return {"keys": [material.jwk() for material in self.published.values()]}


class OidcIssuer:
    def __init__(self, issuer_url: str, audience: str) -> None:
        self.issuer_url = issuer_url
        self.audience = audience
        self.jwks_provider = JWKSProvider()
        self.keys: dict[str, KeyMaterial] = {}
        self.active_kid = ""
        self.rotate()

    def rotate(self) -> str:
        material = generate_key()
        self.keys[material.kid] = material
        self.jwks_provider.publish(material)
        self.active_kid = material.kid
        return self.active_kid

    def retire(self, kid: str) -> None:
        self.jwks_provider.revoke(kid)
        if self.active_kid == kid:
            self.active_kid = next(iter(self.keys), "")

    def discovery(self) -> dict:
        return {
            "issuer": self.issuer_url,
            "jwks_uri": f"{self.issuer_url}/.well-known/jwks.json",
            "authorization_endpoint": f"{self.issuer_url}/authorize",
            "token_endpoint": f"{self.issuer_url}/token",
            "id_token_signing_alg_values_supported": ["RS256"],
        }

    def sign(
        self,
        tenant: str | None = "tenant-a",
        *,
        scopes: tuple[str, ...] = ("ask",),
        subject: str = "user-1",
        ttl: int = 300,
        kid: str | None = None,
        audience: str | None = None,
        issuer: str | None = None,
    ) -> str:
        key_id = kid or self.active_kid
        material = self.keys[key_id]
        now = int(time.time())
        payload = {
            "iss": issuer or self.issuer_url,
            "aud": audience or self.audience,
            "sub": subject,
            "scopes": list(scopes),
            "iat": now,
            "exp": now + ttl,
            "jti": uuid.uuid4().hex,
        }
        if tenant is not None:
            payload["tenant"] = tenant
        return jwt.encode(
            payload,
            material.private_key,
            algorithm="RS256",
            headers={"kid": key_id},
        )


class OidcVerifier:
    """资源服务：拉取/缓存 JWKS，验证 RS256 JWT。"""

    def __init__(
        self,
        discovery: dict,
        jwks_provider: JWKSProvider,
        *,
        audience: str,
        issuer: str,
    ) -> None:
        self.discovery = discovery
        self.jwks_provider = jwks_provider
        self.audience = audience
        self.issuer = issuer
        self.cache: dict[str, object] = {}
        self.refreshes = 0
        self.refresh()

    def refresh(self) -> None:
        jwks = self.jwks_provider.jwks()
        self.cache = {}
        for entry in jwks.get("keys", []):
            if entry.get("kty") != "RSA" or entry.get("alg") != "RS256":
                continue
            public_key = jwt.algorithms.RSAAlgorithm.from_jwk(json.dumps(entry))
            self.cache[entry["kid"]] = public_key
        self.refreshes += 1

    def verify(
        self,
        token: str,
        *,
        required_scope: str | None = None,
    ) -> tuple[dict | None, str]:
        try:
            header = jwt.get_unverified_header(token)
        except Exception:
            return None, "malformed"
        if header.get("alg") != "RS256":
            return None, "unsupported_alg"
        kid = header.get("kid")
        key = self.cache.get(kid)
        if key is None:
            self.refresh()
            key = self.cache.get(kid)
        if key is None:
            return None, "unknown_kid"
        try:
            payload = jwt.decode(
                token,
                key,
                algorithms=["RS256"],
                audience=self.audience,
                issuer=self.issuer,
                options={
                    "require": ["exp", "iat", "iss", "aud", "sub"],
                },
            )
        except jwt.ExpiredSignatureError:
            return None, "expired"
        except jwt.InvalidAudienceError:
            return None, "bad_audience"
        except jwt.InvalidIssuerError:
            return None, "bad_issuer"
        except jwt.InvalidSignatureError:
            return None, "bad_signature"
        except jwt.InvalidAlgorithmError:
            return None, "unsupported_alg"
        except jwt.MissingRequiredClaimError as error:
            return None, f"missing_claim:{error.claim}"
        except jwt.InvalidTokenError as error:
            return None, f"invalid:{type(error).__name__}"

        if not isinstance(payload.get("tenant"), str) or not payload["tenant"]:
            return None, "missing_tenant"
        if required_scope:
            scopes = payload.get("scopes") or []
            if required_scope not in scopes:
                return None, "missing_scope"
        return payload, "ok"


def main() -> None:
    issuer_url = "https://idp.local"
    audience = "rag-api"
    issuer = OidcIssuer(issuer_url, audience)
    discovery = issuer.discovery()
    verifier = OidcVerifier(
        discovery,
        issuer.jwks_provider,
        audience=audience,
        issuer=issuer_url,
    )
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        checks.append((name, condition, detail))
        print(f"  [{'PASS' if condition else 'FAIL'}] {name} {detail}")

    print("=" * 88)
    print("OIDC 风格 RS256 + JWKS 校验")
    print("=" * 88)
    print("Discovery：", json.dumps(discovery, ensure_ascii=False))
    print("JWKS key 字段：", sorted(issuer.jwks_provider.jwks()["keys"][0]))
    print("初始 kid：", issuer.active_kid)

    jwks_entry = issuer.jwks_provider.jwks()["keys"][0]
    check(
        "JWKS 包含 RSA 公钥字段",
        jwks_entry["kty"] == "RSA"
        and jwks_entry["alg"] == "RS256"
        and jwks_entry["kid"] == issuer.active_kid
        and bool(jwks_entry["n"])
        and bool(jwks_entry["e"]),
    )

    token_k1 = issuer.sign("tenant-a", scopes=("ask", "profile"))
    claims, reason = verifier.verify(token_k1, required_scope="ask")
    check(
        "合法 RS256 JWT 通过",
        claims is not None
        and reason == "ok"
        and claims["tenant"] == "tenant-a",
        reason,
    )

    expired = issuer.sign("tenant-a", ttl=-10)
    _, reason = verifier.verify(expired)
    check("过期 token 拒绝", reason == "expired", reason)

    wrong_aud = issuer.sign("tenant-a", audience="other-api")
    _, reason = verifier.verify(wrong_aud)
    check("错误 audience 拒绝", reason == "bad_audience", reason)

    wrong_iss = issuer.sign("tenant-a", issuer="https://evil.local")
    _, reason = verifier.verify(wrong_iss)
    check("错误 issuer 拒绝", reason == "bad_issuer", reason)

    header_part, payload_part, signature_part = token_k1.split(".")
    payload = json.loads(
        base64.urlsafe_b64decode(payload_part + "=" * (-len(payload_part) % 4))
    )
    payload["tenant"] = "tenant-b"
    tampered_payload = base64url_encode(
        json.dumps(payload, separators=(",", ":")).encode("utf-8")
    ).decode("ascii")
    tampered = f"{header_part}.{tampered_payload}.{signature_part}"
    _, reason = verifier.verify(tampered)
    check("篡改 payload 拒绝", reason == "bad_signature", reason)

    # 算法混淆：用 HS256 并伪造 kid，资源服务必须拒绝
    hs_header = base64url_encode(
        json.dumps({"alg": "HS256", "typ": "JWT", "kid": issuer.active_kid}).encode()
    ).decode("ascii")
    hs_payload = base64url_encode(
        json.dumps(
            {
                "iss": issuer_url,
                "aud": audience,
                "sub": "attacker",
                "tenant": "tenant-a",
                "exp": int(time.time()) + 300,
            }
        ).encode()
    ).decode("ascii")
    hs_token = f"{hs_header}.{hs_payload}.{base64url_encode(b'fakesig').decode()}"
    _, reason = verifier.verify(hs_token)
    check("HS256 算法混淆拒绝", reason == "unsupported_alg", reason)

    unknown_kid = issuer.sign("tenant-a", kid=issuer.active_kid)
    unknown_header = base64url_encode(
        json.dumps(
            {
                "alg": "RS256",
                "typ": "JWT",
                "kid": "k-unknown",
            }
        ).encode()
    ).decode("ascii")
    unknown_token = (
        unknown_header
        + "."
        + unknown_kid.split(".")[1]
        + "."
        + unknown_kid.split(".")[2]
    )
    _, reason = verifier.verify(unknown_token)
    check("未知 kid 拒绝", reason == "unknown_kid", reason)

    # 密钥轮换：新 kid 生效，旧 kid 在 JWKS 中继续可用
    old_kid = issuer.active_kid
    new_kid = issuer.rotate()
    print(f"\n密钥轮换：{old_kid} -> {new_kid}")
    print("JWKS 当前 kids：", sorted(issuer.jwks_provider.published))
    check(
        "轮换后 JWKS 同时发布新旧 kid",
        old_kid in issuer.jwks_provider.published
        and new_kid in issuer.jwks_provider.published
        and old_kid != new_kid,
    )
    old_claims, old_reason = verifier.verify(token_k1)
    check(
        "轮换期旧 token 仍可通过",
        old_claims is not None and old_reason == "ok",
        old_reason,
    )
    token_k2 = issuer.sign("tenant-b", scopes=("ask",))
    new_claims, new_reason = verifier.verify(token_k2)
    check(
        "新 kid 签发的 token 通过",
        new_claims is not None
        and new_reason == "ok"
        and new_claims["tenant"] == "tenant-b",
        new_reason,
    )

    # 吊销旧 kid 并刷新 JWKS 缓存
    issuer.retire(old_kid)
    verifier.refresh()
    _, old_reason = verifier.verify(token_k1)
    check(
        "吊销旧 kid 并刷新 JWKS 后旧 token 拒绝",
        old_reason == "unknown_kid",
        old_reason,
    )
    new_claims, new_reason = verifier.verify(token_k2)
    check("吊销后新 token 仍有效", new_claims is not None and new_reason == "ok")

    no_scope = issuer.sign("tenant-a", scopes=("profile",))
    _, reason = verifier.verify(no_scope, required_scope="ask")
    check("缺少 scope 拒绝", reason == "missing_scope", reason)

    missing_tenant = issuer.sign(None, scopes=("ask",))
    _, reason = verifier.verify(missing_tenant)
    check("缺少 tenant claim 拒绝", reason == "missing_tenant", reason)

    malformed = "not-a-jwt"
    _, reason = verifier.verify(malformed)
    check("格式错误拒绝", reason == "malformed", reason)

    failed = [name for name, passed, _ in checks if not passed]
    print("\n" + "=" * 88)
    print(f"结果：{len(checks) - len(failed)}/{len(checks)} PASS")
    print(f"JWKS 刷新次数：{verifier.refreshes}")
    if failed:
        print("失败项：", failed)
        raise SystemExit(1)

    print(
        "\n说明：\n"
        "1. OIDC 资源服务只信任 RS256 白名单算法，按 kid 选公钥；\n"
        "2. 校验 exp/iss/aud/签名/必需 claim，并检查 tenant 与 scope；\n"
        "3. 密钥轮换先发布新公钥、新旧并存，再在吊销后刷新 JWKS 缓存；\n"
        "4. 生产还要设置 JWKS 缓存 TTL、clock skew、HTTPS、token 吊销与审计；\n"
        "5. 不要把 RSA 公钥当 HMAC 密钥（算法混淆攻击），也不要信任未验证 header。"
    )


if __name__ == "__main__":
    main()
