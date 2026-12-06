"""Streamable HTTP MCP server mounted at /mcp inside Colab Hub."""

from __future__ import annotations

import asyncio
import base64
import time
from pathlib import Path
from typing import Any

import httpx

try:
    from mcp.server.mcpserver import MCPServer as _MCPServerClass

    _IS_MCP_V2 = True
except ImportError:
    from mcp.server.fastmcp import FastMCP as _MCPServerClass  # type: ignore[no-redef]

    _IS_MCP_V2 = False

from .config import HubConfig
from .downloader import DownloadManager
from .storage import AssetStore
from .supervisor import AppSupervisor

# Cap single MCP tool waits well below Cloudflare's 100s HTTP timeout
MAX_MCP_WAIT_SECONDS = 45.0


def _make_transport_security() -> Any:
    try:
        from mcp.server.transport_security import TransportSecuritySettings

        return TransportSecuritySettings(enable_dns_rebinding_protection=False)
    except Exception:
        return None


def _create_mcp_instance() -> Any:
    """Create MCPServer (mcp>=2) or FastMCP (mcp<2) configured for /mcp behind custom domains."""
    if _IS_MCP_V2:
        return _MCPServerClass("colab-hub")

    kwargs: dict[str, Any] = {
        "streamable_http_path": "/",
        "stateless_http": True,
        "json_response": True,
    }
    ts = _make_transport_security()
    if ts is not None:
        kwargs["transport_security"] = ts
    try:
        return _MCPServerClass("colab-hub", **kwargs)
    except TypeError:
        kwargs.pop("transport_security", None)
        return _MCPServerClass("colab-hub", **kwargs)


def build_mcp_asgi(mcp: Any) -> tuple[Any, Any]:
    """Return (starlette_asgi_app, async_context_manager_factory) compatible with mcp v1 & v2."""
    if _IS_MCP_V2:
        ts = _make_transport_security()
        asgi_app = mcp.streamable_http_app(
            streamable_http_path="/",
            json_response=True,
            stateless_http=True,
            transport_security=ts,
        )
        return asgi_app, lambda: asgi_app.router.lifespan_context(asgi_app)

    asgi_app = mcp.streamable_http_app()
    if hasattr(mcp, "session_manager"):
        return asgi_app, mcp.session_manager.run
    return asgi_app, lambda: asgi_app.router.lifespan_context(asgi_app)


def create_mcp_server(
    cfg: HubConfig,
    supervisor: AppSupervisor,
    downloader: DownloadManager,
    assets: AssetStore,
    http_client: httpx.AsyncClient,
) -> Any:
    mcp = _create_mcp_instance()

    def _public_base() -> str:
        if cfg.node.cf_hostname:
            return f"https://{cfg.node.cf_hostname}"
        return f"http://127.0.0.1:{cfg.port}"

    async def _ensure_app_running(slug: str) -> dict[str, Any]:
        st = supervisor.get_app_status(slug)
        if st["state"] not in ("running", "starting"):
            await asyncio.to_thread(supervisor.start_app, slug, wait_http_seconds=25.0)
            st = supervisor.get_app_status(slug)
        return st

    @mcp.tool()
    async def hub_status() -> dict[str, Any]:
        """Get Colab Hub node status: GPU VRAM, local NVMe disk, Drive sync stats, running apps, active downloads."""
        return {
            "node_id": cfg.node.node_id,
            "is_primary": cfg.node.is_primary,
            "cf_url": f"https://{cfg.node.cf_hostname}" if cfg.node.cf_hostname else "",
            "gpu": supervisor.gpu_probe().to_dict(),
            "disk": downloader.disk_usage(),
            "storage": assets.sync_stats(),
            "default_packages": downloader.get_default_packages(),
            "apps": supervisor.list_apps(),
            "active_downloads": [j for j in downloader.list_jobs() if j["status"] in ("queued", "running")],
        }

    @mcp.tool()
    async def hub_nodes() -> dict[str, Any]:
        """List all live GPU nodes sharing the same Google Drive (multi-GPU cluster view)."""
        return {"self_node_id": cfg.node.node_id, "nodes": assets.list_cluster_nodes()}

    @mcp.tool()
    async def hub_apps(action: str = "list", slug: str = "", log_lines: int = 80) -> dict[str, Any]:
        """Manage Colab Hub GPU services. action: 'list' | 'start' | 'stop' | 'restart' | 'logs'."""
        act = action.strip().lower()
        if act == "list":
            return {"apps": supervisor.list_apps()}
        if not slug:
            return {"error": "slug is required for start/stop/restart/logs"}
        if act == "start":
            return await asyncio.to_thread(supervisor.start_app, slug, wait_http_seconds=25.0)
        if act == "stop":
            return {"app": await asyncio.to_thread(supervisor.stop_app, slug)}
        if act == "restart":
            return await asyncio.to_thread(supervisor.restart_app, slug)
        if act == "logs":
            return {"slug": slug, "logs": supervisor.tail_logs(slug, lines=log_lines)}
        return {"error": f"Unknown action: {action}"}

    @mcp.tool()
    async def hub_downloads(
        action: str = "status",
        package_id: str = "",
        default_packages: list[str] | None = None,
        custom_kind: str = "",
        custom_source: str = "",
        custom_filename: str = "",
        target_subdir: str = "custom",
        save_to_drive: bool = False,
        job_id: str = "",
    ) -> dict[str, Any]:
        """Manage concurrent model/resource downloads.
        action: 'status' | 'packages' | 'start' | 'custom' | 'cancel' | 'set_defaults' | 'evict'.
        """
        act = action.strip().lower()
        if act in ("status", "packages"):
            return {
                "default_packages": downloader.get_default_packages(),
                "packages": downloader.list_packages_status(),
                "jobs": downloader.list_jobs(),
                "disk": downloader.disk_usage(),
            }
        if act == "start":
            if not package_id:
                return {"error": "package_id is required"}
            return {"job": downloader.start_package_download(package_id, save_to_drive=save_to_drive)}
        if act == "custom":
            return {
                "job": downloader.start_custom_download(
                    kind=custom_kind or "hf_snapshot",
                    source=custom_source,
                    filename=custom_filename,
                    target_subdir=target_subdir,
                    save_to_drive=save_to_drive,
                )
            }
        if act == "cancel":
            return {"cancelled": downloader.cancel_job(job_id)}
        if act == "set_defaults":
            updated = downloader.set_default_packages(default_packages or [])
            return {"default_packages": updated, "persisted_to_drive": cfg.drive_available}
        if act == "evict":
            return {"removed": downloader.delete_package_cache(package_id)}
        return {"error": f"Unknown action: {action}"}

    @mcp.tool()
    async def hub_assets(
        app_slug: str = "",
        kind: str = "",
        query: str = "",
        limit: int = 20,
        refresh: bool = True,
    ) -> dict[str, Any]:
        """List or search generated images/videos stored in Google Drive across all GPU nodes."""
        res = assets.list_assets(app_slug=app_slug, kind=kind, query=query, limit=limit, refresh=refresh)
        base = _public_base()
        for item in res["items"]:
            item["public_file_url"] = f"{base}{item['file_url']}"
            item["public_download_url"] = f"{base}{item['download_url']}"
        return res

    @mcp.tool()
    async def qwen_image_generate(
        prompt: str,
        negative_prompt: str = "",
        aspect_ratio: str = "16:9",
        width: int = 0,
        height: int = 0,
        steps: int = 28,
        cfg_scale: float = 4.0,
        seed: int = -1,
        transparent: bool = False,
        ref_asset_ids: list[str] | None = None,
        wait_seconds: float = 40.0,
    ) -> dict[str, Any]:
        """Generate or edit an image with Qwen-Image-2.1 (100% lossless PNG, auto-saved to Google Drive).
        Auto-starts Qwen-Image-2.1 if stopped. Waits up to 45s (Cloudflare safe); if still running, poll qwen_image_job.
        """
        spec = supervisor.get_spec("qwen-image-21")
        if not spec:
            return {"error": "qwen-image-21 app not registered"}

        if not downloader.is_package_installed("qwen-image-21"):
            job = downloader.start_package_download("qwen-image-21")
            return {
                "status": "downloading_model",
                "message": "Qwen-Image-2.1 model is downloading; check progress via hub_downloads(action='status').",
                "download_job": job,
            }

        await _ensure_app_running("qwen-image-21")
        supervisor.touch_activity("qwen-image-21")

        # Resolve optional reference images from Drive AssetStore
        ref_b64: list[dict[str, str]] = []
        for aid in (ref_asset_ids or [])[:10]:
            fpath, rec = assets.resolve_asset_file(aid)
            if fpath and fpath.is_file():
                ref_b64.append(
                    {
                        "filename": rec["filename"] if rec else fpath.name,
                        "data_b64": base64.b64encode(fpath.read_bytes()).decode("ascii"),
                    }
                )

        payload = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "aspect_ratio": aspect_ratio,
            "width": width,
            "height": height,
            "steps": steps,
            "cfg_scale": cfg_scale,
            "seed": seed,
            "transparent": transparent,
            "ref_images": ref_b64,
        }
        r = await http_client.post(f"http://127.0.0.1:{spec.port}/api/generate_json", json=payload, timeout=30.0)
        if r.status_code != 200:
            return {"error": f"qwen-image-21 rejected request ({r.status_code}): {r.text[:300]}"}
        data = r.json()
        job_id = data.get("job_id")
        if not job_id:
            return data

        capped_wait = max(0.0, min(float(wait_seconds), MAX_MCP_WAIT_SECONDS))
        deadline = time.time() + capped_wait
        while time.time() < deadline:
            jr = await http_client.get(f"http://127.0.0.1:{spec.port}/api/jobs/{job_id}", timeout=10.0)
            if jr.status_code == 200:
                jdata = jr.json()
                if jdata.get("status") in ("done", "error"):
                    if jdata.get("asset_id"):
                        jdata["public_file_url"] = f"{_public_base()}/api/assets/{jdata['asset_id']}/file"
                    return jdata
            await asyncio.sleep(1.5)

        return {
            "status": "running",
            "job_id": job_id,
            "message": "Generation still in progress; poll qwen_image_job(job_id=...) to retrieve final Drive asset.",
        }

    @mcp.tool()
    async def qwen_image_job(job_id: str) -> dict[str, Any]:
        """Poll status of a Qwen-Image-2.1 generation job."""
        spec = supervisor.get_spec("qwen-image-21")
        if not spec:
            return {"error": "qwen-image-21 not registered"}
        r = await http_client.get(f"http://127.0.0.1:{spec.port}/api/jobs/{job_id}", timeout=10.0)
        if r.status_code != 200:
            return {"error": f"status {r.status_code}: {r.text[:200]}"}
        jdata = r.json()
        if jdata.get("asset_id"):
            jdata["public_file_url"] = f"{_public_base()}/api/assets/{jdata['asset_id']}/file"
        return jdata

    @mcp.tool()
    async def h3_video_submit(
        mode: str,
        prompt: str,
        duration_sec: float = 5.0,
        aspect_ratio: str = "16:9",
        seed: int = -1,
        first_frame_asset_id: str = "",
        last_frame_asset_id: str = "",
        ref_image_asset_ids: list[str] | None = None,
        ref_audio_asset_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Submit a MiniMax H3 video generation job (async; poll via h3_video_job).
        mode: 'h3-t2v' | 'h3-fl2v' | 'h3-r2v' | 'h3-lipsync'.
        Automatically checks/downloads required H3 model layers and arbitrates VRAM.
        """
        spec = supervisor.get_spec("minimax-h3")
        if not spec:
            return {"error": "minimax-h3 app not registered"}

        req_pkgs = ["h3-common", "h3-fl2v" if mode in ("h3-t2v", "h3-fl2v") else "h3-ref2v"]
        missing = [p for p in req_pkgs if not downloader.is_package_installed(p)]
        if missing:
            jobs = [downloader.start_package_download(p) for p in missing]
            return {
                "status": "downloading_models",
                "missing_packages": missing,
                "download_jobs": jobs,
                "message": "Required MiniMax H3 model packages are downloading. Check hub_downloads(action='status') and re-submit once completed.",
            }

        await _ensure_app_running("minimax-h3")
        supervisor.touch_activity("minimax-h3")

        def _asset_path(aid: str) -> str:
            if not aid:
                return ""
            p, _ = assets.resolve_asset_file(aid)
            return str(p) if p else ""

        payload = {
            "mode": mode,
            "prompt": prompt,
            "duration_sec": duration_sec,
            "aspect_ratio": aspect_ratio,
            "seed": seed,
            "first_frame_path": _asset_path(first_frame_asset_id),
            "last_frame_path": _asset_path(last_frame_asset_id),
            "ref_image_paths": [p for p in (_asset_path(a) for a in (ref_image_asset_ids or [])) if p],
            "ref_audio_paths": [p for p in (_asset_path(a) for a in (ref_audio_asset_ids or [])) if p],
        }
        r = await http_client.post(f"http://127.0.0.1:{spec.port}/api/submit_json", json=payload, timeout=30.0)
        if r.status_code != 200:
            return {"error": f"minimax-h3 rejected request ({r.status_code}): {r.text[:300]}"}
        return r.json()

    @mcp.tool()
    async def h3_video_job(job_id: str) -> dict[str, Any]:
        """Poll status of a MiniMax H3 video generation job."""
        spec = supervisor.get_spec("minimax-h3")
        if not spec:
            return {"error": "minimax-h3 not registered"}
        r = await http_client.get(f"http://127.0.0.1:{spec.port}/api/jobs/{job_id}", timeout=10.0)
        if r.status_code != 200:
            return {"error": f"status {r.status_code}: {r.text[:200]}"}
        jdata = r.json()
        if jdata.get("asset_id"):
            jdata["public_file_url"] = f"{_public_base()}/api/assets/{jdata['asset_id']}/file"
        return jdata

    return mcp
