"""Main FastAPI application for Colab Hub: Web Console, REST API, Reverse Proxy & Streamable HTTP MCP."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.routing import BaseRoute, Match
from starlette.types import Receive, Scope, Send

from .auth import TokenStore, build_auth_middleware, handle_auth_post, require_intranet
from .catalog import load_catalog
from .config import HubConfig, load_hub_config
from .downloader import DownloadManager
from .mcp_server import build_mcp_asgi, create_mcp_server
from .network import INFO_JSON_PATH, start_cf_login_flow
from .proxy import create_proxy_router
from .storage import AssetStore
from .supervisor import AppSupervisor

WEB_INDEX_PATH = Path(__file__).resolve().parent / "web" / "index.html"


class _ExactAsgiRoute(BaseRoute):
    """Route that dispatches exact path (with or without trailing slash) straight to an ASGI sub-app without 307 redirects."""

    def __init__(self, path: str, asgi_app: Any) -> None:
        self.path = path.rstrip("/") or "/"
        self.asgi_app = asgi_app

    def matches(self, scope: Scope) -> tuple[Match, Scope]:
        if scope["type"] != "http":
            return Match.NONE, {}
        req_path = scope.get("path", "")
        if req_path == self.path or req_path == f"{self.path}/":
            return Match.FULL, {}
        return Match.NONE, {}

    async def handle(self, scope: Scope, receive: Receive, send: Send) -> None:
        new_scope = dict(scope)
        new_scope["path"] = "/"
        new_scope["raw_path"] = b"/"
        await self.asgi_app(new_scope, receive, send)


class DownloadStartReq(BaseModel):
    package_id: str
    save_to_drive: bool | None = None
    force: bool = False


class CustomDownloadReq(BaseModel):
    kind: str = "hf_snapshot"
    source: str
    filename: str = ""
    target_subdir: str = "custom"
    revision: str = "main"
    save_to_drive: bool = False


class DefaultsUpdateReq(BaseModel):
    default_packages: list[str] = Field(default_factory=list)


class RegisterAssetReq(BaseModel):
    app_slug: str
    local_path: str
    prompt: str = ""
    params: dict[str, Any] = Field(default_factory=dict)
    kind: str = ""
    width: int = 0
    height: int = 0
    duration_sec: float = 0.0
    asset_id: str = ""
    sync_now: bool = False


class SetTokenReq(BaseModel):
    token: str


def _read_network_info() -> dict[str, Any]:
    if INFO_JSON_PATH.is_file():
        try:
            return json.loads(INFO_JSON_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def create_app(
    cfg: HubConfig | None = None,
    *,
    token_store: TokenStore | None = None,
    supervisor: AppSupervisor | None = None,
    downloader: DownloadManager | None = None,
    assets: AssetStore | None = None,
    enable_prefetch: bool = True,
    enable_heartbeat: bool = True,
) -> FastAPI:
    eff_cfg = cfg or load_hub_config()
    eff_cfg.ensure_dirs()

    apps_catalog, packages_catalog = load_catalog(eff_cfg.drive_config_dir if eff_cfg.drive_available else None)
    eff_token_store = token_store or TokenStore(eff_cfg.network_state_dir / "access_token.txt")
    eff_assets = assets or AssetStore(eff_cfg)
    eff_downloader = downloader or DownloadManager(eff_cfg, packages_catalog)
    eff_supervisor = supervisor or AppSupervisor(eff_cfg, apps_catalog)

    http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(connect=10.0, read=None, write=120.0, pool=10.0),
        follow_redirects=False,
    )
    mcp = create_mcp_server(eff_cfg, eff_supervisor, eff_downloader, eff_assets, http_client)
    mcp_asgi, mcp_lifespan_factory = build_mcp_asgi(mcp)

    hb_stop = threading.Event()

    def _publish_heartbeat_once() -> None:
        net = _read_network_info()
        gpu = eff_supervisor.gpu_probe().to_dict()
        running_apps = [a["slug"] for a in eff_supervisor.list_apps() if a["state"] in ("running", "starting")]
        active_dls = [j["package_id"] for j in eff_downloader.list_jobs() if j["status"] in ("queued", "running")]
        eff_assets.write_heartbeat(
            {
                "ts_url": net.get("url", ""),
                "ts_ip": net.get("ip", ""),
                "cf_url": net.get("cf_url") or (f"https://{eff_cfg.node.cf_hostname}" if eff_cfg.node.cf_hostname else ""),
                "gpu_name": gpu["name"],
                "vram_used_gb": gpu["vram_used_gb"],
                "vram_total_gb": gpu["vram_total_gb"],
                "running_apps": running_apps,
                "active_downloads": active_dls,
            }
        )

    def _heartbeat_loop() -> None:
        while not hb_stop.wait(25.0):
            try:
                _publish_heartbeat_once()
            except Exception:
                pass

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        async with AsyncExitStack() as stack:
            await stack.enter_async_context(mcp_lifespan_factory())

            if enable_heartbeat:
                _publish_heartbeat_once()
                threading.Thread(target=_heartbeat_loop, name="hub-heartbeat", daemon=True).start()

            if enable_prefetch:
                eff_downloader.run_default_prefetch()

            for slug in eff_cfg.autostart_apps:
                if eff_supervisor.get_spec(slug):
                    threading.Thread(
                        target=lambda s=slug: eff_supervisor.start_app(s, wait_http_seconds=10.0),
                        daemon=True,
                    ).start()

            yield

        hb_stop.set()
        if enable_heartbeat:
            eff_assets.remove_heartbeat()
        await http_client.aclose()
        if supervisor is None:
            eff_supervisor.close()
        if downloader is None:
            eff_downloader.shutdown()
        if assets is None:
            eff_assets.close()

    app = FastAPI(title="Colab Hub", version="0.1.0", lifespan=lifespan)

    # Expose components on app.state for programmatic inspection & tests
    app.state.cfg = eff_cfg
    app.state.token_store = eff_token_store
    app.state.assets = eff_assets
    app.state.downloader = eff_downloader
    app.state.supervisor = eff_supervisor
    app.state.mcp = mcp

    # Order matters (LIFO): auth runs inside CORS so OPTIONS / 401 still carry CORS headers
    app.middleware("http")(build_auth_middleware(eff_token_store))
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Mcp-Session-Id"],
    )

    # ---- Web Console & Auth ----

    @app.get("/", response_class=HTMLResponse)
    async def index_page():
        if WEB_INDEX_PATH.is_file():
            return HTMLResponse(WEB_INDEX_PATH.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>Colab Hub</h1><p>index.html missing</p>")

    @app.post("/_auth")
    async def auth_post(request: Request, token: str = Form(...), next: str = Form("/")):
        secure = request.url.scheme == "https" or bool(request.headers.get("cf-ray"))
        return handle_auth_post(token, next, eff_token_store, secure=secure)

    @app.get("/api/ping")
    async def api_ping():
        return {"ok": True, "node_id": eff_cfg.node.node_id, "ts": time.time()}

    @app.get("/api/health")
    async def api_health(request: Request):
        net = _read_network_info()
        host_origin = f"{request.url.scheme}://{request.headers.get('host', f'127.0.0.1:{eff_cfg.port}')}"
        cf_url = net.get("cf_url") or (f"https://{eff_cfg.node.cf_hostname}" if eff_cfg.node.cf_hostname else "")
        return {
            "ok": True,
            "node": {
                "node_id": eff_cfg.node.node_id,
                "instance_id": eff_cfg.node.instance_id,
                "is_primary": eff_cfg.node.is_primary,
                "cf_hostname": eff_cfg.node.cf_hostname,
                "cf_url": cf_url,
                "ts_hostname": eff_cfg.node.ts_hostname,
                "ts_url": net.get("url", ""),
                "ts_ip": net.get("ip", ""),
                "port": eff_cfg.port,
            },
            "gpu": eff_supervisor.gpu_probe().to_dict(),
            "disk": eff_downloader.disk_usage(),
            "storage": eff_assets.sync_stats(),
            "default_packages": eff_downloader.get_default_packages(),
            "mcp_url": f"{cf_url or host_origin}/mcp",
        }

    @app.get("/api/nodes")
    async def api_nodes():
        return {"self_node_id": eff_cfg.node.node_id, "nodes": eff_assets.list_cluster_nodes()}

    @app.post("/api/set-access-token")
    async def api_set_access_token(request: Request, body: SetTokenReq):
        require_intranet(request)
        try:
            persisted = eff_token_store.set_token(body.token)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {"ok": True, "persisted_to_drive": persisted}

    @app.post("/api/cf-login-url")
    async def api_cf_login_url(request: Request):
        require_intranet(request)
        return await asyncio.to_thread(start_cf_login_flow, eff_cfg)

    @app.post("/api/admin/git-pull")
    async def api_admin_git_pull(request: Request):
        require_intranet(request)
        import subprocess

        res = await asyncio.to_thread(
            subprocess.run,
            ["git", "-C", str(eff_cfg.repo_root), "pull", "--ff-only"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        return {"ok": res.returncode == 0, "stdout": res.stdout.strip(), "stderr": res.stderr.strip()}

    # ---- App Orchestration ----

    @app.get("/api/apps")
    async def api_apps_list():
        apps_list = eff_supervisor.list_apps()
        for item in apps_list:
            req_pkgs = item.get("required_packages") or []
            opt_pkgs = item.get("optional_packages") or []
            item["missing_required_packages"] = [p for p in req_pkgs if not eff_downloader.is_package_installed(p)]
            item["installed_optional_packages"] = [p for p in opt_pkgs if eff_downloader.is_package_installed(p)]
            item["models_ready"] = len(item["missing_required_packages"]) == 0
        return {"apps": apps_list}

    @app.post("/api/apps/{slug}/start")
    async def api_app_start(slug: str):
        if not eff_supervisor.get_spec(slug):
            raise HTTPException(status_code=404, detail=f"Unknown app: {slug}")
        try:
            res = await asyncio.to_thread(eff_supervisor.start_app, slug, wait_http_seconds=20.0)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))
        spec = eff_supervisor.get_spec(slug)
        missing = [p for p in (spec.required_packages if spec else []) if not eff_downloader.is_package_installed(p)]
        res["missing_required_packages"] = missing
        return res

    @app.post("/api/apps/{slug}/stop")
    async def api_app_stop(slug: str):
        if not eff_supervisor.get_spec(slug):
            raise HTTPException(status_code=404, detail=f"Unknown app: {slug}")
        return {"app": await asyncio.to_thread(eff_supervisor.stop_app, slug)}

    @app.post("/api/apps/{slug}/restart")
    async def api_app_restart(slug: str):
        if not eff_supervisor.get_spec(slug):
            raise HTTPException(status_code=404, detail=f"Unknown app: {slug}")
        try:
            return await asyncio.to_thread(eff_supervisor.restart_app, slug)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

    @app.get("/api/apps/{slug}/logs")
    async def api_app_logs(slug: str, lines: int = 120):
        if not eff_supervisor.get_spec(slug):
            raise HTTPException(status_code=404, detail=f"Unknown app: {slug}")
        return {"slug": slug, "logs": eff_supervisor.tail_logs(slug, lines=lines)}

    # ---- Concurrent Download Center ----

    @app.get("/api/downloads")
    async def api_downloads_status():
        return {
            "default_packages": eff_downloader.get_default_packages(),
            "packages": eff_downloader.list_packages_status(),
            "jobs": eff_downloader.list_jobs(),
            "disk": eff_downloader.disk_usage(),
        }

    @app.post("/api/downloads/start")
    async def api_downloads_start(body: DownloadStartReq):
        try:
            job = eff_downloader.start_package_download(
                body.package_id,
                save_to_drive=body.save_to_drive,
                force=body.force,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        return {"job": job}

    @app.post("/api/downloads/custom")
    async def api_downloads_custom(body: CustomDownloadReq):
        try:
            job = eff_downloader.start_custom_download(
                kind=body.kind,
                source=body.source,
                filename=body.filename,
                target_subdir=body.target_subdir,
                revision=body.revision,
                save_to_drive=body.save_to_drive,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {"job": job}

    @app.post("/api/downloads/{job_id}/cancel")
    async def api_downloads_cancel(job_id: str):
        ok = eff_downloader.cancel_job(job_id)
        if not ok:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return {"ok": True, "job_id": job_id}

    @app.put("/api/downloads/defaults")
    async def api_downloads_set_defaults(body: DefaultsUpdateReq):
        updated = eff_downloader.set_default_packages(body.default_packages)
        return {"default_packages": updated, "persisted_to_drive": eff_cfg.drive_available}

    @app.delete("/api/downloads/packages/{package_id}")
    async def api_downloads_evict(package_id: str):
        removed = eff_downloader.delete_package_cache(package_id)
        return {"ok": True, "removed": removed, "disk": eff_downloader.disk_usage()}

    # ---- Unified Cross-GPU Drive Assets ----

    @app.get("/api/assets")
    async def api_assets_list(
        app_slug: str = "",
        kind: str = "",
        query: str = "",
        limit: int = 40,
        offset: int = 0,
        refresh: int = 1,
    ):
        return eff_assets.list_assets(
            app_slug=app_slug,
            kind=kind,
            query=query,
            limit=limit,
            offset=offset,
            refresh=bool(refresh),
        )

    @app.get("/api/assets/{asset_id}/file")
    async def api_asset_file(asset_id: str, download: int = 0):
        fpath, rec = eff_assets.resolve_asset_file(asset_id)
        if not fpath or not rec:
            raise HTTPException(status_code=404, detail="Asset file not found")
        headers = {}
        if download:
            headers["Content-Disposition"] = f'attachment; filename="{rec["filename"]}"'
        return FileResponse(path=str(fpath), media_type=rec.get("mime_type"), headers=headers)

    @app.delete("/api/assets/{asset_id}")
    async def api_asset_delete(asset_id: str):
        ok = eff_assets.delete_asset(asset_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Asset not found")
        return {"ok": True, "id": asset_id}

    @app.post("/api/assets/upload")
    async def api_asset_upload(
        file: UploadFile = File(...),
        app_slug: str = Form("uploads"),
        prompt: str = Form(""),
    ):
        safe_name = Path(file.filename or "upload.bin").name
        dst = eff_cfg.local_work_dir / "outputs" / f"{int(time.time())}_{safe_name}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        content = await file.read()
        dst.write_bytes(content)
        rec = eff_assets.register_asset(app_slug=app_slug, local_path=dst, prompt=prompt)
        return {"asset": rec}

    @app.post("/api/internal/assets/register")
    async def api_internal_register_asset(request: Request, body: RegisterAssetReq):
        require_intranet(request)
        try:
            rec = eff_assets.register_asset(
                app_slug=body.app_slug,
                local_path=body.local_path,
                prompt=body.prompt,
                params=body.params,
                kind=body.kind,
                width=body.width,
                height=body.height,
                duration_sec=body.duration_sec,
                asset_id=body.asset_id,
                sync_now=body.sync_now,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        return {"asset": rec}

    # ---- Reverse Proxy for Sub-Apps (/app/{slug}/*) ----
    app.include_router(create_proxy_router(eff_supervisor, eff_token_store, http_client))

    # ---- Streamable HTTP MCP Endpoint (/mcp, no 307 redirect) ----
    app.router.routes.append(_ExactAsgiRoute("/mcp", mcp_asgi))

    return app


def main() -> None:
    import uvicorn

    cfg = load_hub_config()
    enable_prefetch = os.environ.get("COLAB_HUB_NO_PREFETCH", "0") != "1"
    app = create_app(cfg, enable_prefetch=enable_prefetch)
    uvicorn.run(app, host="0.0.0.0", port=cfg.port, log_level="info", ws_ping_interval=25, ws_ping_timeout=20)


if __name__ == "__main__":
    main()
