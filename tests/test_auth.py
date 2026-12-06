"""Tests for Colab Hub unified authentication middleware (Tailscale intranet vs Cloudflare public)."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Form, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from colab_hub.auth import AUTH_COOKIE, TokenStore, build_auth_middleware, handle_auth_post, require_intranet


def _build_test_app(tmp_path: Path) -> tuple[FastAPI, TokenStore]:
    store = TokenStore(tmp_path / "drive_token.txt", tmp_path / "local_token.txt")
    store.set_token("super-secret-pass-99")
    app = FastAPI()
    app.middleware("http")(build_auth_middleware(store))

    @app.get("/")
    def home():
        return {"ok": True}

    @app.get("/api/ping")
    def ping():
        return {"pong": True}

    @app.get("/api/secret")
    def secret():
        return {"data": "classified"}

    @app.post("/mcp")
    def mcp_echo():
        return {"mcp": "ok"}

    @app.post("/api/admin")
    def admin(request: Request):
        require_intranet(request)
        return {"admin": True}

    @app.post("/_auth")
    def do_auth(token: str = Form(...), next: str = Form("/")):
        return handle_auth_post(token, next, store, secure=False)

    return app, store


def test_intranet_bypass_and_cloudflare_enforcement(tmp_path: Path) -> None:
    app, _ = _build_test_app(tmp_path)
    client = TestClient(app, client=("127.0.0.1", 50000))

    # Localhost (no CF headers) is trusted intranet
    assert client.get("/api/secret").status_code == 200
    assert client.post("/api/admin").status_code == 200

    # Tailscale CGNAT IP (no CF headers) is also trusted intranet
    ts_client = TestClient(app, client=("100.100.10.5", 50000))
    assert ts_client.get("/api/secret").status_code == 200
    assert ts_client.post("/api/admin").status_code == 200

    # Requests arriving through Cloudflare carry CF-Ray -> require auth
    cf = {"CF-Ray": "abc123-LAX", "CF-Connecting-IP": "1.2.3.4"}
    assert client.get("/api/ping", headers=cf).status_code == 200
    assert client.get("/api/secret", headers=cf).status_code == 401
    assert client.post("/mcp", headers=cf).status_code == 401
    assert "text/html" in client.get("/", headers=cf).headers["content-type"]
    assert client.get("/", headers=cf).status_code == 401

    # Bearer token works for API and MCP
    cf_auth = {**cf, "Authorization": "Bearer super-secret-pass-99"}
    assert client.get("/api/secret", headers=cf_auth).status_code == 200
    assert client.post("/mcp", headers=cf_auth).status_code == 200
    # Intranet-only admin endpoint still refuses CF even with valid Bearer token
    assert client.post("/api/admin", headers=cf_auth).status_code == 403

    # Wrong token rejected
    assert client.get("/api/secret", headers={**cf, "Authorization": "Bearer wrong"}).status_code == 401

    # Form login sets HttpOnly cookie and grants subsequent browser access over CF
    login = client.post("/_auth", data={"token": "super-secret-pass-99", "next": "/"}, headers=cf, follow_redirects=False)
    assert login.status_code == 302
    assert AUTH_COOKIE in login.cookies
    cookie_client = TestClient(app, client=("127.0.0.1", 50000), cookies={AUTH_COOKIE: login.cookies[AUTH_COOKIE]})
    assert cookie_client.get("/api/secret", headers=cf).status_code == 200

    # One-time ?token= jump redirects to clean URL with cookie
    jump = client.get("/?token=super-secret-pass-99", headers=cf, follow_redirects=False)
    assert jump.status_code == 302
    assert jump.headers["location"] == "/"
    assert AUTH_COOKIE in jump.cookies
