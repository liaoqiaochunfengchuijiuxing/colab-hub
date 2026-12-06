"""End-to-end integration tests for Colab Hub FastAPI server, Reverse Proxy & Streamable HTTP MCP."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

from fastapi.testclient import TestClient

from colab_hub.auth import TokenStore
from colab_hub.catalog import BUILTIN_APPS, AppSpec
from colab_hub.config import load_hub_config
from colab_hub.server import create_app
from colab_hub.supervisor import AppSupervisor


def test_hub_rest_proxy_assets_and_mcp_e2e(tmp_path: Path) -> None:
    drive_root = tmp_path / "drive" / "colab_hub"
    net_dir = tmp_path / "drive" / "tailscale_colab"
    (tmp_path / "drive").mkdir()

    cfg = load_hub_config(
        drive_root=drive_root,
        local_root=tmp_path / "local_rt",
        network_state_dir=net_dir,
        node_id="main",
        instance_id="e2e-vm",
    )
    token_store = TokenStore(net_dir / "access_token.txt", tmp_path / "local_token.txt")
    token_store.set_token("my-e2e-token-2026")

    # Add a fast dummy app alongside built-in apps to test live reverse proxy
    dummy_dir = tmp_path / "dummy_app"
    dummy_dir.mkdir()
    (dummy_dir / "server.py").write_text(
        textwrap.dedent(
            """
            import json, os, http.server, socketserver
            port = int(os.environ["APP_PORT"])
            class H(http.server.BaseHTTPRequestHandler):
                def log_message(self, *a): pass
                def do_GET(self):
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"hello": "from-subapp", "path": self.path, "prefix": self.headers.get("X-Forwarded-Prefix", "")}).encode())
            socketserver.TCPServer.allow_reuse_address = True
            with socketserver.TCPServer(("127.0.0.1", port), H) as s:
                s.serve_forever()
            """
        ),
        encoding="utf-8",
    )
    apps = dict(BUILTIN_APPS)
    apps["dummy-app"] = AppSpec(
        slug="dummy-app",
        name="Dummy App",
        description="test",
        port=18992,
        vram_gb=1.0,
        app_dir=str(dummy_dir),
        entrypoint="server.py",
        venv_name="dummy",
    )
    sup = AppSupervisor(cfg, apps, skip_venv_setup=True)

    app = create_app(
        cfg,
        token_store=token_store,
        supervisor=sup,
        enable_prefetch=False,
        enable_heartbeat=True,
    )

    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        # 1. Health & Web UI
        assert client.get("/api/ping").status_code == 200
        assert "Colab Hub" in client.get("/").text
        h = client.get("/api/health").json()
        assert h["node"]["node_id"] == "main"
        assert h["default_packages"] == ["qwen-image-21"]

        # 2. Update default download packages (persists to Drive hub.yaml)
        r_def = client.put("/api/downloads/defaults", json={"default_packages": ["qwen-image-21", "h3-common"]})
        assert r_def.status_code == 200
        assert r_def.json()["default_packages"] == ["qwen-image-21", "h3-common"]
        assert (cfg.drive_config_file).is_file()

        # 3. Asset upload + lossless byte retrieval
        png_bytes = b"\x89PNG\r\n\x1a\nEXACT_LOSSLESS_PAYLOAD"
        up = client.post(
            "/api/assets/upload",
            files={"file": ("test.png", png_bytes, "image/png")},
            data={"app_slug": "qwen-image-21", "prompt": "lossless test"},
        )
        assert up.status_code == 200
        aid = up.json()["asset"]["id"]
        dl = client.get(f"/api/assets/{aid}/file")
        assert dl.status_code == 200
        assert dl.content == png_bytes

        # 4. Reverse proxy offline (503) -> start -> live proxy (200)
        assert client.get("/app/dummy-app/api/check").status_code == 503
        st = client.post("/api/apps/dummy-app/start")
        assert st.status_code == 200
        proxied = client.get("/app/dummy-app/hello-path")
        assert proxied.status_code == 200
        assert proxied.json()["hello"] == "from-subapp"
        assert proxied.json()["prefix"] == "/app/dummy-app"
        assert client.post("/api/apps/dummy-app/stop").status_code == 200

        # 5. Streamable HTTP MCP endpoint (/mcp WITHOUT trailing slash -> 200 OK, zero 307 redirect!)
        cf_headers = {
            "CF-Ray": "e2e-ray-1",
            "CF-Connecting-IP": "8.8.8.8",
            "Host": "colab.example.org",
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        }
        init_body = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "pytest-mcp", "version": "1.0"},
            },
        }
        # Unauthenticated over CF -> 401
        unauth = client.post("/mcp", json=init_body, headers=cf_headers, follow_redirects=False)
        assert unauth.status_code == 401

        # Authenticated Bearer over CF -> 200 (no 307!)
        auth_headers = {**cf_headers, "Authorization": "Bearer my-e2e-token-2026"}
        init_resp = client.post("/mcp", json=init_body, headers=auth_headers, follow_redirects=False)
        assert init_resp.status_code == 200, f"Unexpected status {init_resp.status_code}: {init_resp.text}"
        init_json = init_resp.json()
        assert init_json["result"]["serverInfo"]["name"] == "colab-hub"

        # List MCP tools
        tools_resp = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            headers=auth_headers,
            follow_redirects=False,
        )
        assert tools_resp.status_code == 200
        tool_names = {t["name"] for t in tools_resp.json()["result"]["tools"]}
        assert {
            "hub_status",
            "hub_nodes",
            "hub_apps",
            "hub_downloads",
            "hub_assets",
            "qwen_image_generate",
            "h3_video_submit",
        }.issubset(tool_names)

        # Call hub_status tool over MCP
        call_resp = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "hub_status", "arguments": {}}},
            headers=auth_headers,
            follow_redirects=False,
        )
        assert call_resp.status_code == 200
        content_text = call_resp.json()["result"]["content"][0]["text"]
        status_payload = json.loads(content_text)
        assert status_payload["node_id"] == "main"
        assert status_payload["default_packages"] == ["qwen-image-21", "h3-common"]
    sup.close()
