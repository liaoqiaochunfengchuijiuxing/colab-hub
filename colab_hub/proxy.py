"""HTTP, SSE & WebSocket reverse proxy for /app/{slug}/* with Cloudflare 100s keepalive safety."""

from __future__ import annotations

import asyncio
from typing import AsyncIterator

import httpx
import websockets
from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from .auth import TokenStore, is_request_authenticated
from .supervisor import AppSupervisor

HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
}

OFFLINE_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>服务未启动 · Colab Hub</title>
<style>
body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;background:#0b0e14;color:#eef2ff;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC",sans-serif;}
.card{max-width:440px;width:92vw;background:#141822;border:1px solid #283044;border-radius:16px;padding:28px;text-align:center;}
h2{margin:0 0 8px;font-size:20px;}
p{color:#94a3b8;font-size:13px;line-height:1.6;margin:0 0 18px;}
.btn{display:inline-block;padding:10px 18px;border-radius:10px;border:none;background:linear-gradient(135deg,#6366f1,#4f46e5);color:#fff;font-weight:600;font-size:14px;cursor:pointer;text-decoration:none;margin:4px;}
.btn.sec{background:#1e2536;border:1px solid #334155;}
</style>
</head>
<body>
<div class="card">
  <h2>⏸ __NAME__ 当前未运行</h2>
  <p>该服务处于按需休眠状态以节省 GPU 显存。点击下方按钮一键启动（如需释放冲突显存，Hub 会自动调度）。</p>
  <button class="btn" id="startBtn" onclick="startNow()">立即启动服务</button>
  <a class="btn sec" href="/">返回 Hub 控制台</a>
  <p id="msg" style="margin-top:14px;font-size:12px;"></p>
</div>
<script>
async function startNow(){
  const b = document.getElementById('startBtn');
  const m = document.getElementById('msg');
  b.disabled = true; b.textContent = '正在启动...';
  m.textContent = '正在拉起子进程并等待端口就绪...';
  try{
    const r = await fetch('/api/apps/__SLUG__/start', {method:'POST'});
    const d = await r.json();
    if(!r.ok) throw new Error(d.detail || '启动失败');
    m.textContent = '服务已拉起，正在跳转...';
    setTimeout(()=>location.reload(), 1200);
  }catch(e){
    m.style.color='#fca5a5';
    m.textContent = '启动失败: ' + e.message;
    b.disabled = false; b.textContent = '重试启动';
  }
}
</script>
</body>
</html>"""


def create_proxy_router(
    supervisor: AppSupervisor,
    token_store: TokenStore,
    http_client: httpx.AsyncClient,
) -> APIRouter:
    router = APIRouter()

    async def _proxy_http(request: Request, slug: str, rest: str = "") -> StreamingResponse | JSONResponse | HTMLResponse:
        spec = supervisor.get_spec(slug)
        if not spec:
            return JSONResponse({"detail": f"Unknown app: {slug}"}, status_code=404)

        status = supervisor.get_app_status(slug)
        if status["state"] not in ("running", "starting"):
            accept = request.headers.get("accept", "")
            if rest.startswith("api/") or "application/json" in accept:
                return JSONResponse(
                    {"detail": f"App '{slug}' is not running (state={status['state']}). Start via POST /api/apps/{slug}/start."},
                    status_code=503,
                )
            html = OFFLINE_HTML.replace("__NAME__", spec.name).replace("__SLUG__", slug)
            return HTMLResponse(html, status_code=503)

        supervisor.touch_activity(slug)
        qs = request.url.query
        upstream_url = f"http://127.0.0.1:{spec.port}/{rest}" + (f"?{qs}" if qs else "")

        fwd_headers = {
            k: v
            for k, v in request.headers.items()
            if k.lower() not in HOP_BY_HOP
        }
        fwd_headers["X-Forwarded-Prefix"] = f"/app/{slug}"

        body = await request.body()
        req = http_client.build_request(
            method=request.method,
            url=upstream_url,
            headers=fwd_headers,
            content=body if body else None,
        )

        try:
            upstream_resp = await http_client.send(req, stream=True)
        except httpx.HTTPError as exc:
            return JSONResponse({"detail": f"Upstream '{slug}' unreachable: {exc}"}, status_code=502)

        resp_headers = {
            k: v
            for k, v in upstream_resp.headers.items()
            if k.lower() not in HOP_BY_HOP and k.lower() != "content-length"
        }

        async def _stream() -> AsyncIterator[bytes]:
            async for chunk in upstream_resp.aiter_bytes(chunk_size=65536):
                yield chunk

        return StreamingResponse(
            _stream(),
            status_code=upstream_resp.status_code,
            headers=resp_headers,
            media_type=upstream_resp.headers.get("content-type"),
            background=BackgroundTask(upstream_resp.aclose),
        )

    @router.api_route("/app/{slug}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"])
    async def proxy_app_root(request: Request, slug: str):
        return await _proxy_http(request, slug, "")

    @router.api_route("/app/{slug}/{rest:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"])
    async def proxy_app_path(request: Request, slug: str, rest: str):
        return await _proxy_http(request, slug, rest)

    @router.websocket("/app/{slug}/{rest:path}")
    async def proxy_app_ws(websocket: WebSocket, slug: str, rest: str):
        if not is_request_authenticated(websocket, token_store):
            await websocket.close(code=4401)
            return
        spec = supervisor.get_spec(slug)
        if not spec:
            await websocket.close(code=4404)
            return
        supervisor.touch_activity(slug)
        await websocket.accept()

        qs = websocket.url.query
        ws_url = f"ws://127.0.0.1:{spec.port}/{rest}" + (f"?{qs}" if qs else "")
        try:
            async with websockets.connect(
                ws_url,
                ping_interval=25,
                ping_timeout=20,
                max_size=64 * 1024 * 1024,
            ) as upstream:

                async def client_to_upstream() -> None:
                    while True:
                        msg = await websocket.receive()
                        if msg["type"] == "websocket.disconnect":
                            break
                        if msg.get("text") is not None:
                            await upstream.send(msg["text"])
                        elif msg.get("bytes") is not None:
                            await upstream.send(msg["bytes"])

                async def upstream_to_client() -> None:
                    async for data in upstream:
                        if isinstance(data, bytes):
                            await websocket.send_bytes(data)
                        else:
                            await websocket.send_text(data)

                t1 = asyncio.create_task(client_to_upstream())
                t2 = asyncio.create_task(upstream_to_client())
                done, pending = await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
                for p in pending:
                    p.cancel()
                for d in done:
                    if not d.cancelled():
                        _ = d.exception()
        except (WebSocketDisconnect, Exception):
            pass
        finally:
            try:
                await websocket.close()
            except Exception:
                pass

    return router
