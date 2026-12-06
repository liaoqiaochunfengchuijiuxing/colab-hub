"""Unified authentication middleware for Colab Hub Web UI, Reverse Proxy & MCP."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import os
import secrets
from pathlib import Path
from typing import Callable

from fastapi import HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from starlette.requests import HTTPConnection

AUTH_COOKIE = "colab_hub_auth"
TS_NET_V4 = ipaddress.ip_network("100.64.0.0/10")
TS_NET_V6 = ipaddress.ip_network("fd7a:115c:a1e0::/48")


AUTH_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>访问验证 · Colab Hub</title>
<style>
body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;background:#0b0e14;color:#eef2ff;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;}
.box{width:380px;max-width:92vw;background:#141822;border:1px solid #283044;border-radius:16px;padding:28px;box-shadow:0 20px 60px rgba(0,0,0,.45);}
h2{margin:0 0 8px;font-size:19px;}
p{margin:0 0 18px;font-size:12px;color:#94a3b8;line-height:1.65;}
input{width:100%;box-sizing:border-box;padding:11px 12px;border-radius:10px;border:1px solid #283044;background:#1b2130;color:#fff;font-size:14px;margin-bottom:14px;outline:none;}
input:focus{border-color:#6366f1;}
button{width:100%;padding:11px;border:none;border-radius:10px;background:linear-gradient(135deg,#6366f1,#4f46e5);color:#fff;font-weight:600;font-size:14px;cursor:pointer;}
.err{color:#fca5a5;font-size:12px;margin-bottom:12px;padding:8px 10px;border-radius:8px;background:rgba(239,68,68,.12);border:1px solid rgba(239,68,68,.35);}
code{background:#1b2130;padding:2px 5px;border-radius:4px;font-size:11px;color:#c7d2fe;}
</style>
</head>
<body>
<div class="box">
  <h2>🔐 Colab Hub 访问验证</h2>
  <p>请输入 Google Drive 中 <code>tailscale_colab/access_token.txt</code> 里的访问密码（验证后 30 天内免再次输入），或从 Tailscale 内网入口一键免密进入。</p>
  __ERR__
  <form method="post" action="/_auth">
    <input type="hidden" name="next" value="__NEXT__"/>
    <input type="password" name="token" placeholder="输入访问密码 / Access Token" required autofocus/>
    <button type="submit">验证并进入控制台</button>
  </form>
</div>
</body>
</html>"""


class TokenStore:
    """Reads and atomically updates the persistent access token without printing plaintext."""

    def __init__(self, drive_token_path: Path, local_token_path: Path = Path("/tmp/colab_access_token")) -> None:
        self.drive_token_path = drive_token_path
        self.local_token_path = local_token_path

    def get_token(self) -> str:
        env_tok = os.environ.get("COLAB_ACCESS_TOKEN", "").strip()
        if env_tok:
            return env_tok
        for p in (self.local_token_path, self.drive_token_path):
            if p.is_file():
                try:
                    tok = p.read_text(encoding="utf-8").strip()
                    if tok:
                        return tok
                except OSError:
                    continue
        tok = secrets.token_urlsafe(24)
        self.set_token(tok)
        return tok

    def set_token(self, new_token: str) -> bool:
        tok = new_token.strip()
        if len(tok) < 4:
            raise ValueError("Token must be at least 4 characters")
        self.local_token_path.parent.mkdir(parents=True, exist_ok=True)
        self.local_token_path.write_text(tok, encoding="utf-8")
        try:
            os.chmod(self.local_token_path, 0o600)
        except OSError:
            pass

        persisted_drive = False
        if self.drive_token_path.parent.is_dir():
            tmp = self.drive_token_path.with_suffix(".tmp")
            tmp.write_text(tok, encoding="utf-8")
            os.replace(tmp, self.drive_token_path)
            persisted_drive = True
        return persisted_drive

    @staticmethod
    def cookie_signature(token: str) -> str:
        return hmac.new(token.encode("utf-8"), b"colab-hub-cookie-v1", hashlib.sha256).hexdigest()


def is_trusted_intranet(request: HTTPConnection) -> bool:
    """True only for direct loopback or Tailscale intranet requests (never Cloudflare-proxied requests)."""
    if request.headers.get("cf-connecting-ip") or request.headers.get("cf-ray"):
        return False
    host = request.client.host if request.client else ""
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    if ip.is_loopback:
        return True
    return (ip in TS_NET_V4) or (ip in TS_NET_V6)


def extract_bearer_or_header_token(request: HTTPConnection) -> str:
    auth = request.headers.get("authorization", "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return request.headers.get("x-access-token", "").strip()


def is_request_authenticated(request: HTTPConnection, token_store: TokenStore) -> bool:
    if is_trusted_intranet(request):
        return True
    expected = token_store.get_token()
    header_tok = extract_bearer_or_header_token(request)
    if header_tok and hmac.compare_digest(header_tok, expected):
        return True
    cookie_val = request.cookies.get(AUTH_COOKIE, "")
    if cookie_val and hmac.compare_digest(cookie_val, token_store.cookie_signature(expected)):
        return True
    return False


def _safe_next_url(raw: str) -> str:
    val = (raw or "/").strip()
    if not val.startswith("/") or val.startswith("//"):
        return "/"
    return val


def build_auth_middleware(token_store: TokenStore) -> Callable:
    async def auth_middleware(request: Request, call_next):
        path = request.url.path
        # Allow CORS preflight, login handler, minimal liveness ping, and MCP OAuth discovery probes
        if (
            request.method == "OPTIONS"
            or path in ("/_auth", "/api/ping")
            or path.startswith("/.well-known/")
            or is_trusted_intranet(request)
        ):
            return await call_next(request)

        expected = token_store.get_token()
        sig = token_store.cookie_signature(expected)

        # Support one-time ?token=... jump URL -> set 30-day HttpOnly cookie and strip query param
        query_tok = request.query_params.get("token", "").strip()
        if query_tok and hmac.compare_digest(query_tok, expected):
            clean_target = _safe_next_url(path)
            resp = RedirectResponse(url=clean_target, status_code=302)
            resp.set_cookie(
                key=AUTH_COOKIE,
                value=sig,
                max_age=86400 * 30,
                httponly=True,
                secure=(request.url.scheme == "https" or bool(request.headers.get("cf-ray"))),
                samesite="lax",
            )
            return resp

        if is_request_authenticated(request, token_store):
            return await call_next(request)

        if path.startswith("/api/") or path.startswith("/mcp"):
            return JSONResponse(
                {"detail": "Unauthorized. Provide Authorization: Bearer <token> or valid session cookie."},
                status_code=401,
                headers={"WWW-Authenticate": 'Bearer realm="colab-hub"'},
            )

        html = AUTH_HTML.replace("__ERR__", "").replace("__NEXT__", _safe_next_url(path))
        return HTMLResponse(html, status_code=401)

    return auth_middleware


def handle_auth_post(token: str, next_url: str, token_store: TokenStore, secure: bool) -> HTMLResponse | RedirectResponse:
    expected = token_store.get_token()
    safe_next = _safe_next_url(next_url)
    if hmac.compare_digest(token.strip(), expected):
        resp = RedirectResponse(url=safe_next, status_code=302)
        resp.set_cookie(
            key=AUTH_COOKIE,
            value=token_store.cookie_signature(expected),
            max_age=86400 * 30,
            httponly=True,
            secure=secure,
            samesite="lax",
        )
        return resp
    html = (
        AUTH_HTML.replace("__ERR__", '<div class="err">密码错误，请检查 Google Drive 中的 access_token.txt 后重试。</div>')
        .replace("__NEXT__", safe_next)
    )
    return HTMLResponse(html, status_code=401)


def require_intranet(request: Request) -> None:
    if not is_trusted_intranet(request):
        raise HTTPException(status_code=403, detail="Only accessible from local/Tailscale intranet")
