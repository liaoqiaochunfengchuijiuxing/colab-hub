#!/usr/bin/env python3
"""MiniMax H3 Video Studio sub-app managed by Colab Hub (wraps pinned ComfyUI + Drive sync)."""

from __future__ import annotations

import atexit
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from workflows import (
    ASPECTS,
    COMFYUI_COMMIT,
    LICENSE_NOTICE,
    MODE_REQUIRED_PACKAGES,
    MODEL_FILENAMES,
    build_h3_graph,
)

PORT = int(os.environ.get("APP_PORT", "18002"))
COMFY_PORT = int(os.environ.get("COMFY_PORT", "18188"))
HUB_BASE_URL = os.environ.get("HUB_BASE_URL", "http://127.0.0.1:7860").rstrip("/")
HUB_APP_SLUG = os.environ.get("HUB_APP_SLUG", "minimax-h3")
MODELS_DIR = Path(os.environ.get("HUB_MODELS_DIR", "/content/hub_runtime/models")) / "comfy_models"
WORK_DIR = Path(os.environ.get("HUB_WORK_DIR", "/content/hub_runtime/work/minimax-h3"))
COMFY_DIR = WORK_DIR / "ComfyUI"
OUT_DIR = WORK_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HISTORY_INDEX = OUT_DIR / "history.json"

COMFY_BASE = f"http://127.0.0.1:{COMFY_PORT}"

STATE: dict[str, Any] = {
    "comfy_status": "starting",  # starting | ready | error
    "message": "正在初始化 ComfyUI 运行环境 ...",
    "error": None,
    "started_at": datetime.now().isoformat(timespec="seconds"),
}

COMFY_PROC: subprocess.Popen | None = None
JOBS_LOCK = threading.RLock()
JOBS: dict[str, dict[str, Any]] = {}
HISTORY_LOCK = threading.RLock()


def check_installed_layers() -> dict[str, bool]:
    def _has(subdir: str, key: str) -> bool:
        p = MODELS_DIR / subdir / MODEL_FILENAMES[key]
        return p.is_file() and p.stat().st_size > 1024 * 1024

    return {
        "h3-common": _has("text_encoders", "encoder")
        and _has("vae", "video_vae")
        and _has("vae", "audio_vae"),
        "h3-fl2v": _has("diffusion_models", "fl2va") and _has("loras", "fl2v_turbo"),
        "h3-ref2v": _has("diffusion_models", "ref2va") and _has("loras", "ref2v_turbo"),
    }


def _link_model_dirs() -> None:
    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        src = MODELS_DIR / sub
        src.mkdir(parents=True, exist_ok=True)
        dst = COMFY_DIR / "models" / sub
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink():
            if dst.resolve() == src.resolve():
                continue
            dst.unlink()
        elif dst.is_dir():
            for item in src.iterdir():
                if item.name.endswith(".part"):
                    continue
                link_t = dst / item.name
                if link_t.is_symlink() and not link_t.exists():
                    link_t.unlink(missing_ok=True)
                if not link_t.exists():
                    try:
                        link_t.symlink_to(item)
                    except OSError:
                        pass
            continue
        try:
            dst.symlink_to(src)
        except OSError:
            dst.mkdir(parents=True, exist_ok=True)


def _install_comfy_requirements() -> None:
    """Install ComfyUI's own pinned requirements.txt into the isolated minimax-h3 venv."""
    req_file = COMFY_DIR / "requirements.txt"
    marker = COMFY_DIR / ".hub_deps_commit"
    if not req_file.is_file():
        return
    if marker.is_file() and marker.read_text(encoding="utf-8").strip() == COMFYUI_COMMIT:
        return

    STATE["message"] = "正在安装 ComfyUI 核心依赖 (requirements.txt，首次约需 30–60 秒) ..."
    print(f"[MiniMax-H3] {STATE['message']}", flush=True)
    if shutil.which("uv"):
        cmd = ["uv", "pip", "install", "--python", sys.executable, "-r", str(req_file)]
    else:
        cmd = [sys.executable, "-m", "pip", "install", "-q", "-r", str(req_file)]
    res = subprocess.run(cmd, cwd=str(COMFY_DIR), capture_output=True, text=True, timeout=900)
    if res.returncode != 0:
        tail = ((res.stderr or "") + "\n" + (res.stdout or "")).strip()[-1200:]
        raise RuntimeError(f"ComfyUI requirements install failed (rc={res.returncode}): {tail}")
    marker.write_text(COMFYUI_COMMIT, encoding="utf-8")
    print("[MiniMax-H3] ComfyUI dependencies installed cleanly.", flush=True)


def _tail_file(path: Path, lines: int = 40) -> str:
    if not path.is_file():
        return ""
    return "\n".join(path.read_text(encoding="utf-8", errors="ignore").splitlines()[-lines:])


def _ensure_comfyui_and_launch() -> None:
    global COMFY_PROC
    log_path = WORK_DIR / "comfyui.log"
    try:
        if not (COMFY_DIR / "main.py").is_file():
            STATE["message"] = f"正在克隆 ComfyUI (commit {COMFYUI_COMMIT[:8]}) ..."
            print(f"[MiniMax-H3] {STATE['message']}", flush=True)
            COMFY_DIR.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["git", "clone", "--depth", "1", "https://github.com/comfyanonymous/ComfyUI.git", str(COMFY_DIR)],
                check=True,
                timeout=180,
            )
            subprocess.run(
                ["git", "-C", str(COMFY_DIR), "fetch", "--depth", "1", "origin", COMFYUI_COMMIT],
                check=True,
                timeout=120,
            )
            subprocess.run(
                ["git", "-C", str(COMFY_DIR), "checkout", COMFYUI_COMMIT],
                check=True,
                timeout=60,
            )

        _install_comfy_requirements()
        _link_model_dirs()

        # Terminate any stale ComfyUI process on COMFY_PORT
        if platform.system().lower() != "windows":
            subprocess.run(["pkill", "-f", f"main\\.py.*--port {COMFY_PORT}"], capture_output=True)
            time.sleep(0.4)

        STATE["message"] = f"正在启动本地 ComfyUI 引擎 (127.0.0.1:{COMFY_PORT}) ..."
        print(f"[MiniMax-H3] {STATE['message']}", flush=True)
        log_f = open(log_path, "wb")
        kwargs: dict[str, Any] = {
            "cwd": str(COMFY_DIR),
            "stdout": log_f,
            "stderr": subprocess.STDOUT,
        }
        if platform.system().lower() != "windows":
            kwargs["start_new_session"] = True

        COMFY_PROC = subprocess.Popen(
            [
                sys.executable,
                "main.py",
                "--listen",
                "127.0.0.1",
                "--port",
                str(COMFY_PORT),
                "--disable-auto-launch",
            ],
            **kwargs,
        )

        # Wait up to 180s for ComfyUI HTTP server
        for _ in range(360):
            if COMFY_PROC.poll() is not None:
                tail = _tail_file(log_path, 40)
                print(f"[MiniMax-H3] ComfyUI exited (rc={COMFY_PROC.returncode}). Log tail:\n{tail}", flush=True)
                last_lines = " | ".join([ln.strip() for ln in tail.splitlines()[-4:] if ln.strip()])
                raise RuntimeError(f"ComfyUI exited early (rc={COMFY_PROC.returncode}): {last_lines[:320]}")
            try:
                with urllib.request.urlopen(f"{COMFY_BASE}/system_stats", timeout=2) as resp:
                    if resp.status == 200:
                        STATE["comfy_status"] = "ready"
                        STATE["error"] = None
                        STATE["message"] = "ComfyUI 引擎就绪"
                        print("[MiniMax-H3] ComfyUI ready", flush=True)
                        return
            except Exception:
                time.sleep(0.5)
        tail = _tail_file(log_path, 30)
        print(f"[MiniMax-H3] ComfyUI startup timed out. Log tail:\n{tail}", flush=True)
        raise TimeoutError("Timed out waiting for ComfyUI HTTP endpoint")
    except Exception as exc:
        STATE["comfy_status"] = "error"
        STATE["error"] = f"{type(exc).__name__}: {exc}"
        STATE["message"] = f"ComfyUI 启动失败: {STATE['error']}"
        print(f"[MiniMax-H3] ERROR: {STATE['message']}", flush=True)
        traceback.print_exc()


def _cleanup_comfy() -> None:
    global COMFY_PROC
    if COMFY_PROC is not None and COMFY_PROC.poll() is None:
        try:
            if platform.system().lower() != "windows":
                os.killpg(os.getpgid(COMFY_PROC.pid), signal.SIGTERM)
            else:
                COMFY_PROC.terminate()
            COMFY_PROC.wait(timeout=8)
        except Exception:
            try:
                COMFY_PROC.kill()
            except Exception:
                pass
    COMFY_PROC = None


atexit.register(_cleanup_comfy)


def load_history() -> list[dict[str, Any]]:
    with HISTORY_LOCK:
        items: list[dict[str, Any]] = []
        if HISTORY_INDEX.is_file():
            try:
                data = json.loads(HISTORY_INDEX.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    items = data
            except Exception:
                items = []
        known = {it.get("filename") for it in items if isinstance(it, dict)}
        # Auto-discover any completed MP4/WebM files in OUT_DIR not yet indexed
        if OUT_DIR.is_dir():
            extras: list[dict[str, Any]] = []
            for p in sorted(OUT_DIR.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
                if p.is_file() and p.suffix.lower() in (".mp4", ".webm", ".mov") and p.name not in known:
                    extras.append(
                        {
                            "id": p.stem,
                            "asset_id": "",
                            "mode": "h3",
                            "filename": p.name,
                            "video_url": f"api/videos/{p.name}",
                            "prompt": p.name,
                            "duration_sec": 0,
                            "aspect_ratio": "",
                            "seed": 0,
                            "elapsed": 0,
                            "created_at": datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                        }
                    )
            if extras:
                items = extras + items
        return items


def append_history(entry: dict[str, Any]) -> None:
    with HISTORY_LOCK:
        items = [it for it in load_history() if it.get("filename") != entry.get("filename")]
        items.insert(0, entry)
        items = items[:100]
        tmp = HISTORY_INDEX.with_suffix(".tmp")
        tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, HISTORY_INDEX)


def register_with_hub(local_path: Path, prompt: str, duration_sec: float, params: dict[str, Any]) -> str:
    payload = json.dumps(
        {
            "app_slug": HUB_APP_SLUG,
            "local_path": str(local_path),
            "prompt": prompt,
            "kind": "video",
            "duration_sec": duration_sec,
            "params": params,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{HUB_BASE_URL}/api/internal/assets/register",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return str((data.get("asset") or {}).get("id") or "")
    except Exception as exc:
        print(f"[H3 HubSync] warn: failed to register asset: {exc}", flush=True)
        return ""


def _stage_file_to_comfy_input(src_path: Path) -> str:
    input_dir = COMFY_DIR / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    ext = src_path.suffix or ".bin"
    name = f"hub_{uuid.uuid4().hex[:10]}{ext}"
    shutil.copy2(src_path, input_dir / name)
    return name


def _run_h3_job(
    job_id: str,
    mode: str,
    prompt: str,
    duration_sec: float,
    aspect_ratio: str,
    seed: int,
    turbo: bool,
    first_frame_name: str,
    last_frame_name: str,
    ref_image_names: list[str],
    ref_audio_names: list[str],
    drive_audio_name: str,
) -> None:
    def _update(**kw: Any) -> None:
        with JOBS_LOCK:
            if job_id in JOBS:
                JOBS[job_id].update(kw)

    t0 = time.time()
    _update(status="running", started_at=t0, message="正在构建 H3 ComfyUI 工作流 ...")
    try:
        if STATE["comfy_status"] != "ready":
            raise RuntimeError(f"ComfyUI 引擎未就绪: {STATE['message']}")

        _link_model_dirs()
        layers = check_installed_layers()
        missing = [pkg for pkg in MODE_REQUIRED_PACKAGES[mode] if not layers.get(pkg)]
        if missing:
            raise RuntimeError(f"缺少模型包 {missing}，请先在 Colab Hub 并发下载中心下载后再提交。")

        graph, actual_seed, num_frames = build_h3_graph(
            mode=mode,
            prompt=prompt,
            duration_sec=duration_sec,
            aspect_ratio=aspect_ratio,
            seed=seed,
            turbo=turbo,
            first_frame_name=first_frame_name,
            last_frame_name=last_frame_name,
            ref_image_names=ref_image_names,
            ref_audio_names=ref_audio_names,
            drive_audio_name=drive_audio_name,
        )

        client_id = f"hub-{job_id[:8]}"
        ws_stop = threading.Event()
        node_labels = {
            "UNETLoader": "加载视频主干模型",
            "LoraLoaderModelOnly": "加载 Turbo LoRA",
            "CLIPLoader": "加载 Qwen3-VL 文本编码器",
            "VAELoader": "加载音视频 VAE",
            "LoadImage": "读取输入图片",
            "LoadAudio": "读取输入音频",
            "MiniMaxH3ImageToVideo": "编码提示词与首尾帧",
            "MiniMaxH3ReferenceToVideo": "编码提示词与参考素材",
            "MiniMaxH3AddGuide": "注入音频驱动口型引导",
            "SamplerCustomAdvanced": "GPU 采样去噪推理",
            "VAEDecode": "解码视频帧",
            "VAEDecodeAudio": "解码原生音频",
            "CreateVideo": "合成 24fps 音视频流",
            "SaveVideo": "封装输出 MP4 原片",
        }

        def _watch_comfy_ws() -> None:
            try:
                import websockets.sync.client as ws_sync  # type: ignore

                with ws_sync.connect(f"ws://127.0.0.1:{COMFY_PORT}/ws?clientId={client_id}", open_timeout=5) as ws:
                    while not ws_stop.is_set():
                        try:
                            raw = ws.recv(timeout=1.0)
                        except TimeoutError:
                            continue
                        if not isinstance(raw, str):
                            continue
                        try:
                            ev = json.loads(raw)
                        except Exception:
                            continue
                        etype = ev.get("type")
                        edata = ev.get("data") or {}
                        if etype == "executing":
                            nid = str(edata.get("node") or "")
                            if nid and nid in graph:
                                ct = graph[nid].get("class_type", "")
                                label = node_labels.get(ct, ct or f"节点 {nid}")
                                _update(stage=label, message=f"正在执行：{label} ...")
                        elif etype == "progress":
                            val = int(edata.get("value") or 0)
                            mx = int(edata.get("max") or 0)
                            if mx > 0:
                                pct = min(99, max(1, int(val * 100 / mx)))
                                _update(
                                    step=val,
                                    total_steps=mx,
                                    progress_pct=pct,
                                    message=f"GPU 采样去噪推理 ({val}/{mx}) ...",
                                )
            except Exception:
                pass

        ws_thread = threading.Thread(target=_watch_comfy_ws, daemon=True)
        ws_thread.start()

        body = json.dumps({"prompt": graph, "client_id": client_id}).encode("utf-8")
        req = urllib.request.Request(
            f"{COMFY_BASE}/prompt",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        prompt_id = res.get("prompt_id")
        if not prompt_id:
            ws_stop.set()
            raise RuntimeError(f"ComfyUI rejected workflow: {res}")

        _update(prompt_id=prompt_id, seed=actual_seed, num_frames=num_frames, message="已提交至 ComfyUI，正在 GPU 推理视频与原生音频 ...")

        out_video: Path | None = None
        try:
            while True:
                time.sleep(1.5)
                elapsed = round(time.time() - t0, 1)
                _update(elapsed=elapsed)
                if elapsed > 1800:
                    raise TimeoutError("H3 video generation timed out after 30 minutes")

                with urllib.request.urlopen(f"{COMFY_BASE}/history/{prompt_id}", timeout=15) as hresp:
                    hist = json.loads(hresp.read().decode("utf-8"))
                entry = hist.get(prompt_id)
                if not entry:
                    continue

                status_info = entry.get("status") or {}
                if status_info.get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI execution error: {status_info.get('messages')}")

                outputs = entry.get("outputs") or {}
                for node_out in outputs.values():
                    for key in ("videos", "gifs", "images"):
                        for item in node_out.get(key) or []:
                            fn = item.get("filename")
                            sub = item.get("subfolder") or ""
                            if fn and fn.lower().endswith((".mp4", ".webm", ".mov")):
                                candidate = COMFY_DIR / "output" / sub / fn
                                if candidate.is_file():
                                    out_video = candidate
                                    break
                        if out_video:
                            break
                    if out_video:
                        break
                if out_video or status_info.get("completed"):
                    break
        finally:
            ws_stop.set()

        if not out_video or not out_video.is_file():
            raise RuntimeError("ComfyUI finished without producing an output video file")

        final_name = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{mode}_{job_id[:8]}{out_video.suffix}"
        final_path = OUT_DIR / final_name
        shutil.copy2(out_video, final_path)

        total_sec = round(time.time() - t0, 2)
        params = {
            "mode": mode,
            "aspect_ratio": aspect_ratio,
            "duration_sec": duration_sec,
            "num_frames": num_frames,
            "seed": actual_seed,
            "turbo": turbo,
        }
        asset_id = register_with_hub(final_path, prompt.strip(), duration_sec, params)
        record = {
            "id": job_id,
            "asset_id": asset_id,
            "mode": mode,
            "filename": final_name,
            "video_url": f"api/videos/{final_name}",
            "prompt": prompt.strip(),
            "duration_sec": duration_sec,
            "aspect_ratio": aspect_ratio,
            "seed": actual_seed,
            "elapsed": total_sec,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        append_history(record)
        _update(
            status="done",
            progress_pct=100,
            elapsed=total_sec,
            asset_id=asset_id,
            message=f"生成完成（{total_sec}s，已同步云盘）",
            result=record,
        )
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        _update(status="error", elapsed=round(time.time() - t0, 2), error=err, message=err)
        traceback.print_exc()


class SubmitJsonReq(BaseModel):
    mode: str = "h3-t2v"
    prompt: str
    duration_sec: float = 5.0
    aspect_ratio: str = "16:9"
    seed: int = -1
    turbo: bool = True
    first_frame_path: str = ""
    last_frame_path: str = ""
    ref_image_paths: list[str] = Field(default_factory=list)
    ref_audio_paths: list[str] = Field(default_factory=list)
    drive_audio_path: str = ""


app = FastAPI(title="MiniMax H3 Video Studio (Colab Hub App)")
_proxy_client: httpx.AsyncClient | None = None


@app.on_event("startup")
async def _startup() -> None:
    global _proxy_client
    _proxy_client = httpx.AsyncClient(timeout=httpx.Timeout(connect=10.0, read=None, write=120.0, pool=10.0))
    threading.Thread(target=_ensure_comfyui_and_launch, daemon=True).start()


@app.on_event("shutdown")
async def _shutdown() -> None:
    if _proxy_client:
        await _proxy_client.aclose()
    _cleanup_comfy()


def _is_busy() -> bool:
    with JOBS_LOCK:
        return any(j.get("status") in ("queued", "running") for j in JOBS.values())


@app.get("/api/health")
def api_health() -> JSONResponse:
    layers = check_installed_layers()
    return JSONResponse(
        {
            "ok": True,
            "comfy_status": STATE["comfy_status"],
            "model_loaded": STATE["comfy_status"] == "ready",
            "message": STATE["message"],
            "error": STATE["error"],
            "layers": layers,
            "busy": _is_busy(),
            "license_notice": LICENSE_NOTICE,
        }
    )


@app.get("/api/history")
def api_history() -> JSONResponse:
    items = [it for it in load_history() if (OUT_DIR / it["filename"]).is_file()]
    return JSONResponse({"items": items})


@app.get("/api/videos/{filename}")
def api_video(filename: str) -> FileResponse:
    safe = Path(filename).name
    p = OUT_DIR / safe
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Video not found")
    return FileResponse(p, media_type="video/mp4", filename=safe)


def _snapshot_job(j: dict[str, Any]) -> dict[str, Any]:
    snap = dict(j)
    if snap.get("status") == "running" and snap.get("started_at"):
        snap["elapsed"] = round(time.time() - snap["started_at"], 1)
    return snap


@app.get("/api/jobs")
def api_jobs_list() -> JSONResponse:
    with JOBS_LOCK:
        items = [_snapshot_job(j) for j in JOBS.values()]
    items.sort(key=lambda x: x.get("created_ts", 0), reverse=True)
    return JSONResponse({"items": items[:30]})


@app.get("/api/jobs/{job_id}")
def api_job(job_id: str) -> JSONResponse:
    with JOBS_LOCK:
        j = JOBS.get(job_id)
        if not j:
            raise HTTPException(status_code=404, detail="Job not found")
        snap = _snapshot_job(j)
    return JSONResponse(snap)


def _start_job_thread(**kwargs: Any) -> dict[str, Any]:
    job_id = uuid.uuid4().hex
    with JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "mode": kwargs["mode"],
            "prompt": str(kwargs.get("prompt") or "").strip(),
            "status": "queued",
            "stage": "排队中",
            "step": 0,
            "total_steps": 4 if kwargs.get("turbo", True) else 20,
            "progress_pct": 0,
            "elapsed": 0.0,
            "created_ts": time.time(),
            "message": "任务已排队 ...",
            "asset_id": "",
            "result": None,
            "error": None,
        }
    threading.Thread(target=_run_h3_job, kwargs={"job_id": job_id, **kwargs}, daemon=True).start()
    return {"job_id": job_id, "status": "queued", "mode": kwargs["mode"], "license_notice": LICENSE_NOTICE}


@app.post("/api/submit_json")
def api_submit_json(body: SubmitJsonReq) -> JSONResponse:
    ff = _stage_file_to_comfy_input(Path(body.first_frame_path)) if body.first_frame_path and Path(body.first_frame_path).is_file() else ""
    lf = _stage_file_to_comfy_input(Path(body.last_frame_path)) if body.last_frame_path and Path(body.last_frame_path).is_file() else ""
    r_imgs = [_stage_file_to_comfy_input(Path(p)) for p in body.ref_image_paths if Path(p).is_file()]
    r_auds = [_stage_file_to_comfy_input(Path(p)) for p in body.ref_audio_paths if Path(p).is_file()]
    d_aud = _stage_file_to_comfy_input(Path(body.drive_audio_path)) if body.drive_audio_path and Path(body.drive_audio_path).is_file() else (r_auds[0] if body.mode == "h3-lipsync" and r_auds else "")

    return JSONResponse(
        _start_job_thread(
            mode=body.mode,
            prompt=body.prompt,
            duration_sec=body.duration_sec,
            aspect_ratio=body.aspect_ratio,
            seed=body.seed,
            turbo=body.turbo,
            first_frame_name=ff,
            last_frame_name=lf,
            ref_image_names=r_imgs,
            ref_audio_names=r_auds,
            drive_audio_name=d_aud,
        )
    )


async def _save_upload_to_comfy(upload: UploadFile | None) -> str:
    if upload is None or not upload.filename:
        return ""
    raw = await upload.read()
    if not raw:
        return ""
    input_dir = COMFY_DIR / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(upload.filename).suffix or ".bin"
    name = f"hub_{uuid.uuid4().hex[:10]}{ext}"
    (input_dir / name).write_bytes(raw)
    return name


@app.post("/api/submit")
async def api_submit_form(
    mode: str = Form("h3-t2v"),
    prompt: str = Form(...),
    duration_sec: float = Form(5.0),
    aspect_ratio: str = Form("16:9"),
    seed: int = Form(-1),
    turbo: bool = Form(True),
    first_frame: UploadFile | None = File(default=None),
    last_frame: UploadFile | None = File(default=None),
    drive_audio: UploadFile | None = File(default=None),
    ref_images: list[UploadFile] = File(default=[]),
    ref_audios: list[UploadFile] = File(default=[]),
) -> JSONResponse:
    ff = await _save_upload_to_comfy(first_frame)
    lf = await _save_upload_to_comfy(last_frame)
    da = await _save_upload_to_comfy(drive_audio)
    r_imgs = [n for n in [await _save_upload_to_comfy(f) for f in ref_images[:9]] if n]
    r_auds = [n for n in [await _save_upload_to_comfy(f) for f in ref_audios[:3]] if n]
    return JSONResponse(
        _start_job_thread(
            mode=mode,
            prompt=prompt,
            duration_sec=duration_sec,
            aspect_ratio=aspect_ratio,
            seed=seed,
            turbo=turbo,
            first_frame_name=ff,
            last_frame_name=lf,
            ref_image_names=r_imgs,
            ref_audio_names=r_auds,
            drive_audio_name=da,
        )
    )


@app.api_route("/comfy/{rest:path}", methods=["GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS"])
async def proxy_comfy(request: Request, rest: str = ""):
    if STATE["comfy_status"] != "ready" or _proxy_client is None:
        return JSONResponse({"detail": "ComfyUI not ready"}, status_code=503)
    qs = request.url.query
    url = f"{COMFY_BASE}/{rest}" + (f"?{qs}" if qs else "")
    body = await request.body()
    req = _proxy_client.build_request(request.method, url, content=body if body else None)
    resp = await _proxy_client.send(req, stream=True)
    return StreamingResponse(
        resp.aiter_bytes(),
        status_code=resp.status_code,
        media_type=resp.headers.get("content-type"),
        background=BackgroundTask(resp.aclose),
    )


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>MiniMax H3 视频工作台 · Colab Hub</title>
<style>
:root{--bg:#0b0e14;--panel:#131824;--panel2:#1a2132;--border:#263046;--text:#eef2ff;--muted:#94a3b8;--accent:#6366f1;--ok:#10b981;--warn:#f59e0b;--err:#ef4444;}
*{box-sizing:border-box;}
body{margin:0;background:var(--bg);color:var(--text);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;}
header{display:flex;justify-content:space-between;align-items:center;padding:12px 20px;border-bottom:1px solid var(--border);background:rgba(19,24,36,.95);position:sticky;top:0;z-index:20;flex-wrap:wrap;gap:10px;}
.brand{display:flex;align-items:center;gap:10px;font-weight:700;}
.badge{padding:3px 9px;border-radius:999px;font-size:11px;font-weight:600;border:1px solid var(--border);background:var(--panel2);}
.badge.ok{border-color:rgba(16,185,129,.45);color:#6ee7b7;background:rgba(16,185,129,.12);}
.badge.warn{border-color:rgba(245,158,11,.45);color:#fcd34d;background:rgba(245,158,11,.12);}
main{display:grid;grid-template-columns:440px 1fr;gap:18px;padding:18px 20px;max-width:1680px;margin:0 auto;}
@media(max-width:1024px){main{grid-template-columns:1fr;}}
.card{background:var(--panel);border:1px solid var(--border);border-radius:14px;padding:16px;display:flex;flex-direction:column;gap:12px;}
.tabs{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;}
.tab{padding:8px 6px;border-radius:9px;border:1px solid var(--border);background:var(--panel2);color:var(--muted);font-size:12px;font-weight:600;cursor:pointer;}
.tab.active{background:rgba(99,102,241,.22);border-color:var(--accent);color:#fff;}
label{display:block;font-size:12px;font-weight:600;color:#cbd5e1;margin-bottom:5px;}
textarea,input,select{width:100%;background:var(--panel2);border:1px solid var(--border);color:var(--text);border-radius:9px;padding:9px 10px;font-size:13px;font-family:inherit;}
textarea{min-height:110px;resize:vertical;}
.row3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;}
.btn{padding:10px 14px;border-radius:10px;border:1px solid var(--border);background:var(--panel2);color:var(--text);font-weight:600;font-size:13px;cursor:pointer;text-decoration:none;display:inline-flex;align-items:center;justify-content:center;gap:6px;}
.btn.primary{background:linear-gradient(135deg,#6366f1,#4f46e5);border-color:transparent;color:#fff;width:100%;}
.btn:disabled{opacity:.5;cursor:not-allowed;}
.notice{font-size:11px;color:#fcd34d;background:rgba(245,158,11,.08);border:1px solid rgba(245,158,11,.25);border-radius:8px;padding:8px 10px;line-height:1.5;}
.stage{min-height:480px;background:#07090f;border:1px solid var(--border);border-radius:14px;display:flex;align-items:center;justify-content:center;padding:14px;}
.stage video{max-width:100%;max-height:70vh;border-radius:10px;}
.hist{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:10px;}
.hist-item{background:var(--panel2);border:1px solid var(--border);border-radius:10px;overflow:hidden;cursor:pointer;}
.hist-item video{width:100%;aspect-ratio:16/9;object-fit:cover;display:block;}
.hist-item div{padding:7px 9px;font-size:11px;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.err{color:#fca5a5;font-size:12px;background:rgba(239,68,68,.12);border:1px solid rgba(239,68,68,.35);padding:8px 10px;border-radius:8px;display:none;}
</style>
</head>
<body>
<header>
  <div class="brand">
    <a class="btn" href="/" style="padding:5px 10px;font-size:12px;">← Colab Hub</a>
    <span>🎬 MiniMax H3 视频工作台</span>
    <span class="badge">768p · 24fps · 原生音视频</span>
  </div>
  <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;" id="layerBadges">
    <span class="badge warn" id="comfyBadge">ComfyUI 初始化中...</span>
    <a class="btn" href="comfy/" target="_blank" style="padding:5px 10px;font-size:12px;">原生 ComfyUI ↗</a>
  </div>
</header>
<main>
  <section class="card">
    <div class="tabs">
      <button class="tab active" data-m="h3-t2v" onclick="setMode('h3-t2v')">文生视频</button>
      <button class="tab" data-m="h3-fl2v" onclick="setMode('h3-fl2v')">首尾帧</button>
      <button class="tab" data-m="h3-r2v" onclick="setMode('h3-r2v')">参考生视频</button>
      <button class="tab" data-m="h3-lipsync" onclick="setMode('h3-lipsync')">音频对口型</button>
    </div>

    <div class="notice">ℹ️ MiniMax H3 Community License 对美国、英国、韩国及欧盟地区存在使用限制说明，本界面仅提醒不阻断，请自行确认符合许可证要求。</div>

    <div>
      <label>视频提示词（参考图可用 @图片1、@图片2，参考音色可用 @音频1）</label>
      <textarea id="prompt" placeholder="描述镜头运动、角色动作、环境声效与台词..."></textarea>
    </div>

    <div id="fl2vInputs" style="display:none;">
      <label>首帧图片（必填）</label>
      <input type="file" id="firstFrame" accept="image/*"/>
      <label style="margin-top:8px;">尾帧图片（可选）</label>
      <input type="file" id="lastFrame" accept="image/*"/>
    </div>

    <div id="r2vInputs" style="display:none;">
      <label>参考图（1–9 张，提示词中用 @图片1 引用）</label>
      <input type="file" id="refImages" accept="image/*" multiple/>
      <div id="refAudioBox" style="margin-top:8px;">
        <label>参考音色音频（可选，最多 3 段，用 @音频1 引用）</label>
        <input type="file" id="refAudios" accept="audio/*" multiple/>
      </div>
      <div id="driveAudioBox" style="margin-top:8px;display:none;">
        <label>驱动台词音频（必填，3–15 秒 WAV/MP3）</label>
        <input type="file" id="driveAudio" accept="audio/*"/>
      </div>
    </div>

    <div class="row3">
      <div><label>时长 (3–15s)</label><input id="dur" type="number" value="5" min="3" max="15"/></div>
      <div>
        <label>画幅</label>
        <select id="aspect">
          <option value="16:9">16:9 (1344×768)</option>
          <option value="9:16">9:16 (768×1344)</option>
          <option value="1:1">1:1 (1024×1024)</option>
        </select>
      </div>
      <div><label>Seed (-1随机)</label><input id="seed" type="number" value="-1"/></div>
    </div>

    <label style="display:flex;align-items:center;justify-content:space-between;background:var(--panel2);padding:9px 11px;border-radius:9px;border:1px solid var(--border);margin:0;">
      <span>Turbo 4 步快速模式（关闭为 20 步精推）</span>
      <input id="turbo" type="checkbox" checked style="width:17px;height:17px;"/>
    </label>

    <button id="subBtn" class="btn primary" onclick="submitJob()">🎬 生成视频并自动入云盘</button>
    <div id="progWrap" style="display:none;background:var(--panel2);border:1px solid var(--border);border-radius:10px;padding:10px 12px;">
      <div style="display:flex;justify-content:space-between;align-items:center;font-size:12px;margin-bottom:6px;">
        <strong id="progTitle" style="color:#c7d2fe;">任务进行中</strong>
        <span id="progElapsed" style="color:var(--muted);">0s</span>
      </div>
      <div style="height:8px;background:#0f172a;border-radius:999px;overflow:hidden;border:1px solid var(--border);">
        <div id="progFill" style="height:100%;width:8%;background:linear-gradient(90deg,#6366f1,#10b981);transition:width .3s;"></div>
      </div>
      <div id="statusMsg" style="font-size:12px;color:var(--muted);margin-top:6px;"></div>
    </div>
    <div id="errBox" class="err"></div>
  </section>

  <section style="display:flex;flex-direction:column;gap:14px;">
    <div id="stage" class="stage">
      <div style="color:var(--muted);text-align:center;">选择模式并提交后，生成的 24fps 带音频 MP4 将在此播放并自动归档至 Google Drive。</div>
    </div>
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <span id="metaText" style="font-size:12px;color:var(--muted);"></span>
      <a id="dlBtn" class="btn" style="display:none;" download>⬇ 下载原片 MP4</a>
    </div>
    <div class="card">
      <label style="margin:0;">最近生成视频（完整记录在 Colab Hub ☁️ 云盘作品库）</label>
      <div id="hist" class="hist"></div>
    </div>
  </section>
</main>
<script>
if(!location.pathname.endsWith('/')) history.replaceState(null,'',location.pathname+'/');
let mode = 'h3-t2v';

function setMode(m){
  mode = m;
  document.querySelectorAll('.tab').forEach(b => b.classList.toggle('active', b.dataset.m === m));
  document.getElementById('fl2vInputs').style.display = m === 'h3-fl2v' ? 'block' : 'none';
  document.getElementById('r2vInputs').style.display = (m === 'h3-r2v' || m === 'h3-lipsync') ? 'block' : 'none';
  document.getElementById('refAudioBox').style.display = m === 'h3-r2v' ? 'block' : 'none';
  document.getElementById('driveAudioBox').style.display = m === 'h3-lipsync' ? 'block' : 'none';
}

async function pollHealth(){
  try {
    const r = await fetch('api/health'); const d = await r.json();
    const box = document.getElementById('layerBadges');
    const cCls = d.comfy_status === 'ready' ? 'ok' : (d.comfy_status === 'error' ? 'err' : 'warn');
    const l = d.layers || {};
    box.innerHTML = `
      <span class="badge ${cCls}">ComfyUI: ${d.comfy_status === 'ready' ? '就绪' : d.message || d.comfy_status}</span>
      <span class="badge ${l['h3-common']?'ok':'warn'}">h3-common ${l['h3-common']?'✓':'未下'}</span>
      <span class="badge ${l['h3-fl2v']?'ok':'warn'}">h3-fl2v ${l['h3-fl2v']?'✓':'未下'}</span>
      <span class="badge ${l['h3-ref2v']?'ok':'warn'}">h3-ref2v ${l['h3-ref2v']?'✓':'未下'}</span>
      <a class="btn" href="comfy/" target="_blank" style="padding:5px 10px;font-size:12px;">原生 ComfyUI ↗</a>`;
    document.getElementById('subBtn').disabled = d.comfy_status !== 'ready' || Boolean(activeJobId);
    if(d.comfy_status === 'error' && d.error){
      const err = document.getElementById('errBox');
      err.textContent = d.message || d.error;
      err.style.display = 'block';
    }
  } catch {}
}

async function loadHistory(){
  try {
    const r = await fetch('api/history'); const d = await r.json();
    document.getElementById('hist').innerHTML = (d.items || []).map(it =>
      `<div class="hist-item" onclick='showVideo(${JSON.stringify(it)})'><video src="${it.video_url}" muted preload="metadata"></video><div>${it.mode} · ${it.prompt}</div></div>`
    ).join('');
  } catch {}
}

function showVideo(it){
  document.getElementById('stage').innerHTML = `<video src="${it.video_url}" controls autoplay loop></video>`;
  document.getElementById('metaText').textContent = `${it.mode} · ${it.aspect_ratio} · ${it.duration_sec}s · seed=${it.seed} · 耗时 ${it.elapsed}s` + (it.asset_id ? ` · Drive ID: ${it.asset_id}` : '');
  const dl = document.getElementById('dlBtn');
  dl.href = it.video_url; dl.download = it.filename; dl.style.display = 'inline-flex';
}

let activeJobId = null;
let jobPollTimer = null;

function renderJobProgress(jd){
  const wrap = document.getElementById('progWrap');
  const title = document.getElementById('progTitle');
  const elapsed = document.getElementById('progElapsed');
  const fill = document.getElementById('progFill');
  const msg = document.getElementById('statusMsg');
  const err = document.getElementById('errBox');

  wrap.style.display = 'block';
  const promptShort = (jd.prompt || '').slice(0, 28) + ((jd.prompt || '').length > 28 ? '…' : '');
  title.textContent = `[${jd.mode || 'h3'}] ${promptShort || jd.job_id.slice(0,8)}`;
  elapsed.textContent = `${jd.elapsed || 0}s`;
  const pct = jd.status === 'done' ? 100 : Math.max(8, Number(jd.progress_pct || 0));
  fill.style.width = pct + '%';
  msg.textContent = jd.message || jd.stage || jd.status;

  if(jd.status === 'error'){
    err.textContent = jd.error || '视频生成失败';
    err.style.display = 'block';
  }
}

async function pollJobsState(){
  try {
    const r = await fetch('api/jobs');
    const d = await r.json();
    const items = d.items || [];
    const running = items.find(j => j.status === 'running' || j.status === 'queued');
    if(running){
      activeJobId = running.job_id;
      document.getElementById('subBtn').disabled = true;
      renderJobProgress(running);
      return;
    }
    // If a tracked job just finished (including after a page refresh), show it automatically!
    if(activeJobId){
      const finished = items.find(j => j.job_id === activeJobId);
      activeJobId = null;
      document.getElementById('subBtn').disabled = false;
      if(finished){
        renderJobProgress(finished);
        if(finished.status === 'done' && finished.result){
          showVideo(finished.result);
          loadHistory();
        }
      }
    } else if(items.length && items[0].status === 'done' && !document.querySelector('#stage video')){
      // On fresh load/refresh with a completed job, preview latest result cleanly
      if(items[0].result) showVideo(items[0].result);
    }
  } catch {}
}

async function submitJob(){
  const err = document.getElementById('errBox'); err.style.display='none';
  const prompt = document.getElementById('prompt').value.trim();
  if(!prompt){ err.textContent='请填写提示词'; err.style.display='block'; return; }

  const fd = new FormData();
  fd.append('mode', mode);
  fd.append('prompt', prompt);
  fd.append('duration_sec', document.getElementById('dur').value);
  fd.append('aspect_ratio', document.getElementById('aspect').value);
  fd.append('seed', document.getElementById('seed').value);
  fd.append('turbo', document.getElementById('turbo').checked ? 'true' : 'false');

  if(mode === 'h3-fl2v'){
    const ff = document.getElementById('firstFrame').files[0];
    const lf = document.getElementById('lastFrame').files[0];
    if(ff) fd.append('first_frame', ff);
    if(lf) fd.append('last_frame', lf);
  }
  if(mode === 'h3-r2v' || mode === 'h3-lipsync'){
    for(const f of document.getElementById('refImages').files) fd.append('ref_images', f);
    if(mode === 'h3-r2v') for(const f of document.getElementById('refAudios').files) fd.append('ref_audios', f);
    if(mode === 'h3-lipsync'){
      const da = document.getElementById('driveAudio').files[0];
      if(da) fd.append('drive_audio', da);
    }
  }

  const btn = document.getElementById('subBtn'); btn.disabled = true;
  document.getElementById('progWrap').style.display = 'block';
  document.getElementById('progFill').style.width = '6%';
  document.getElementById('statusMsg').textContent = '正在提交任务...';
  try {
    const r = await fetch('api/submit', {method:'POST', body: fd});
    const d = await r.json();
    if(!r.ok) throw new Error(d.detail || '提交失败');
    activeJobId = d.job_id;
    await pollJobsState();
  } catch(e){
    err.textContent = e.message; err.style.display='block';
    btn.disabled = false;
  }
}

pollHealth(); loadHistory(); pollJobsState();
setInterval(pollHealth, 4000);
jobPollTimer = setInterval(pollJobsState, 1800);
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(INDEX_HTML)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="info")
