#!/usr/bin/env python3
"""Qwen-Image-2.1 Web Studio sub-app managed by Colab Hub (lossless PNG + async Drive registration)."""

from __future__ import annotations

import base64
import gc
import inspect
import io
import json
import os
import random
import threading
import time
import traceback
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from PIL import Image
from pydantic import BaseModel, Field

PORT = int(os.environ.get("APP_PORT", "18001"))
HUB_BASE_URL = os.environ.get("HUB_BASE_URL", "http://127.0.0.1:7860").rstrip("/")
HUB_APP_SLUG = os.environ.get("HUB_APP_SLUG", "qwen-image-21")
MODEL_ID = os.environ.get("QWEN_IMAGE_MODEL", "Qwen/Qwen-Image-2.1")
WORK_DIR = Path(os.environ.get("HUB_WORK_DIR", "/content/hub_runtime/work/qwen-image-21"))
OUT_DIR = WORK_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HISTORY_INDEX = OUT_DIR / "history.json"

MAX_SEED = 2147483647
MAX_REF_IMAGES = 10

ASPECT_PRESETS: dict[str, tuple[int, int]] = {
    "1:1": (1024, 1024),
    "16:9": (1344, 768),
    "9:16": (768, 1344),
    "4:3": (1184, 864),
    "3:4": (864, 1184),
    "2k-1:1": (2048, 2048),
    "2k-16:9": (2752, 1536),
    "2k-9:16": (1536, 2752),
}

STATE: dict[str, Any] = {
    "model_id": MODEL_ID,
    "model_status": "loading",  # loading | ready | error
    "load_message": "正在初始化 QwenImage21Pipeline ...",
    "load_seconds": None,
    "error": None,
    "gpu": None,
    "vram_total_gb": None,
    "pipe_sig": [],
    "started_at": datetime.now().isoformat(timespec="seconds"),
}

PIPE: Any = None
PIPE_LOCK = threading.Lock()
JOBS_LOCK = threading.RLock()
JOBS: dict[str, dict[str, Any]] = {}
HISTORY_LOCK = threading.RLock()


def get_gpu_stats() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"gpu": "CPU", "vram_total_gb": 0.0, "vram_allocated_gb": 0.0, "vram_reserved_gb": 0.0}
    props = torch.cuda.get_device_properties(0)
    return {
        "gpu": torch.cuda.get_device_name(0),
        "vram_total_gb": round(props.total_memory / (1024**3), 2),
        "vram_allocated_gb": round(torch.cuda.memory_allocated(0) / (1024**3), 2),
        "vram_reserved_gb": round(torch.cuda.memory_reserved(0) / (1024**3), 2),
    }


def load_history() -> list[dict[str, Any]]:
    with HISTORY_LOCK:
        if HISTORY_INDEX.is_file():
            try:
                data = json.loads(HISTORY_INDEX.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return data
            except Exception:
                pass
        return []


def append_history(entry: dict[str, Any]) -> None:
    with HISTORY_LOCK:
        items = load_history()
        items.insert(0, entry)
        items = items[:120]
        tmp = HISTORY_INDEX.with_suffix(".tmp")
        tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, HISTORY_INDEX)


def register_with_hub(
    local_path: Path,
    prompt: str,
    width: int,
    height: int,
    params: dict[str, Any],
) -> str:
    """Register lossless PNG with Colab Hub so it archives asynchronously to Google Drive."""
    payload = json.dumps(
        {
            "app_slug": HUB_APP_SLUG,
            "local_path": str(local_path),
            "prompt": prompt,
            "kind": "image",
            "width": width,
            "height": height,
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
        print(f"[HubSync] warn: failed to register asset with Hub: {exc}", flush=True)
        return ""


def load_model_worker() -> None:
    global PIPE
    t0 = time.time()
    try:
        gpu = get_gpu_stats()
        STATE["gpu"] = gpu["gpu"]
        STATE["vram_total_gb"] = gpu["vram_total_gb"]
        STATE["load_message"] = f"正在导入 QwenImage21Pipeline 并加载 {MODEL_ID} (BF16) ..."
        print(f"[QwenLoader] {STATE['load_message']}", flush=True)

        from diffusers import QwenImage21Pipeline

        try:
            pipe = QwenImage21Pipeline.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
        except TypeError:
            pipe = QwenImage21Pipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)

        if torch.cuda.is_available():
            vram_gb = gpu["vram_total_gb"]
            if vram_gb >= 55:
                STATE["load_message"] = f"检测到 {vram_gb:.1f} GiB 大显存，全量加载至 GPU ..."
                pipe = pipe.to("cuda")
            else:
                STATE["load_message"] = f"检测到 {vram_gb:.1f} GiB 显存，启用 CPU Offload ..."
                pipe.enable_model_cpu_offload()

        if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling(
                tile_sample_min_height=1536,
                tile_sample_min_width=1536,
                tile_sample_stride_height=1152,
                tile_sample_stride_width=1152,
            )

        sig_params = list(inspect.signature(pipe.__call__).parameters.keys())
        PIPE = pipe
        STATE["pipe_sig"] = sig_params
        STATE["load_seconds"] = round(time.time() - t0, 1)
        STATE["model_status"] = "ready"
        STATE["load_message"] = f"模型就绪（耗时 {STATE['load_seconds']}s）"
        print(f"[QwenLoader] Ready in {STATE['load_seconds']}s", flush=True)
    except Exception as exc:
        STATE["model_status"] = "error"
        STATE["error"] = f"{type(exc).__name__}: {exc}"
        STATE["load_message"] = f"加载失败: {STATE['error']}"
        print(f"[QwenLoader] Error: {STATE['load_message']}", flush=True)
        traceback.print_exc()


def align_dim(val: int | None, step: int = 32, min_v: int = 256, max_v: int = 3072) -> int | None:
    if val is None or val <= 0:
        return None
    clamped = max(min_v, min(max_v, int(val)))
    return max(min_v, (clamped // step) * step)


def run_generation_job(
    job_id: str,
    prompt: str,
    negative_prompt: str,
    width: int | None,
    height: int | None,
    steps: int,
    seed: int,
    true_cfg_scale: float,
    rgba_mode: bool,
    ref_images: list[Image.Image],
) -> None:
    def _update(**kw: Any) -> None:
        with JOBS_LOCK:
            if job_id in JOBS:
                JOBS[job_id].update(kw)

    t0 = time.time()
    _update(status="running", started_at=t0, message="等待 GPU 队列 ...")

    try:
        if PIPE is None or STATE["model_status"] != "ready":
            raise RuntimeError(f"模型尚未就绪: {STATE['model_status']} ({STATE.get('load_message')})")

        final_prompt = prompt.strip()
        if rgba_mode:
            low = final_prompt.lower()
            if "rgba" not in low and "transparent" not in low and "透明" not in final_prompt:
                final_prompt = (
                    f"This is an RGBA image with transparency. {final_prompt} "
                    "The image has alpha channel and the background is transparent."
                )

        sig_params = set(STATE.get("pipe_sig") or [])
        with PIPE_LOCK:
            _update(message="正在编码提示词与参考图 ...", step=0, total_steps=steps)

            if hasattr(PIPE, "vae") and hasattr(PIPE.vae, "enable_tiling"):
                max_side = max(width or 0, height or 0)
                tile, stride = (1024, 768) if max_side > 1536 else (1536, 1152)
                PIPE.vae.enable_tiling(
                    tile_sample_min_height=tile,
                    tile_sample_min_width=tile,
                    tile_sample_stride_height=stride,
                    tile_sample_stride_width=stride,
                )

            device = "cuda" if torch.cuda.is_available() else "cpu"
            generator = torch.Generator(device=device).manual_seed(int(seed))

            kwargs: dict[str, Any] = {
                "prompt": final_prompt,
                "num_inference_steps": int(steps),
                "generator": generator,
            }
            if ref_images:
                kwargs["image"] = ref_images if len(ref_images) > 1 else ref_images[0]
            if width is not None:
                kwargs["width"] = width
            if height is not None:
                kwargs["height"] = height

            if negative_prompt.strip():
                if "negative_prompt" in sig_params:
                    kwargs["negative_prompt"] = negative_prompt.strip()
                if "true_cfg_scale" in sig_params:
                    kwargs["true_cfg_scale"] = float(true_cfg_scale)
            elif true_cfg_scale > 1.0 and "true_cfg_scale" in sig_params:
                kwargs["true_cfg_scale"] = float(true_cfg_scale)

            if "use_kv_cache" in sig_params and ref_images:
                vram_total = float(STATE.get("vram_total_gb") or 0)
                kwargs["use_kv_cache"] = len(ref_images) <= (10 if vram_total >= 80 else 4)

            if "callback_on_step_end" in sig_params:
                def _on_step(_pipe: Any, step_index: int, _timestep: Any, cb_kwargs: dict[str, Any]) -> dict[str, Any]:
                    cur = step_index + 1
                    _update(
                        step=cur,
                        total_steps=steps,
                        elapsed=round(time.time() - t0, 1),
                        message=f"去噪推理中 ({cur}/{steps}) ...",
                    )
                    return cb_kwargs

                kwargs["callback_on_step_end"] = _on_step

            t_infer = time.time()
            with torch.inference_mode():
                result = PIPE(**kwargs)
            image: Image.Image = result.images[0]
            infer_sec = round(time.time() - t_infer, 2)

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # 100% lossless PNG: only strip unused all-255 alpha channel on opaque images
        has_transparency = False
        if image.mode == "RGBA":
            min_a, _max_a = image.getchannel("A").getextrema()
            if min_a < 255:
                has_transparency = True
            elif not rgba_mode:
                image = image.convert("RGB")
        elif image.mode == "LA":
            min_a, _max_a = image.getchannel("A").getextrema()
            has_transparency = min_a < 255

        filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{job_id[:8]}.png"
        out_path = OUT_DIR / filename
        image.save(out_path, format="PNG")
        total_sec = round(time.time() - t0, 2)

        params = {
            "negative_prompt": negative_prompt.strip(),
            "steps": steps,
            "seed": seed,
            "true_cfg_scale": true_cfg_scale,
            "rgba_mode": rgba_mode,
            "num_ref_images": len(ref_images),
            "infer_seconds": infer_sec,
            "mode": image.mode,
            "has_alpha": has_transparency,
        }
        asset_id = register_with_hub(out_path, prompt.strip(), image.width, image.height, params)

        entry = {
            "id": job_id,
            "asset_id": asset_id,
            "filename": filename,
            "image_url": f"api/images/{filename}",
            "prompt": prompt.strip(),
            "width": image.width,
            "height": image.height,
            "mode": image.mode,
            "has_alpha": has_transparency,
            "steps": steps,
            "seed": seed,
            "true_cfg_scale": true_cfg_scale,
            "rgba_mode": rgba_mode,
            "num_ref_images": len(ref_images),
            "infer_seconds": infer_sec,
            "elapsed": total_sec,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        append_history(entry)
        _update(
            status="done",
            step=steps,
            total_steps=steps,
            elapsed=total_sec,
            asset_id=asset_id,
            message=f"生成完成（{total_sec}s，已同步云盘）",
            result=entry,
        )
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        _update(status="error", elapsed=round(time.time() - t0, 2), error=err_msg, message=err_msg)
        traceback.print_exc()
    finally:
        gc.collect()


class RefImageB64(BaseModel):
    filename: str = "ref.png"
    data_b64: str


class GenerateJsonReq(BaseModel):
    prompt: str
    negative_prompt: str = ""
    aspect_ratio: str = "16:9"
    width: int = 0
    height: int = 0
    steps: int = 28
    cfg_scale: float = 4.0
    seed: int = -1
    transparent: bool = False
    ref_images: list[RefImageB64] = Field(default_factory=list)


app = FastAPI(title="Qwen-Image-2.1 Studio (Colab Hub App)")


@app.on_event("startup")
def _startup() -> None:
    threading.Thread(target=load_model_worker, daemon=True).start()


def _is_busy() -> bool:
    with JOBS_LOCK:
        return any(j.get("status") in ("queued", "running") for j in JOBS.values())


@app.get("/api/health")
def api_health() -> JSONResponse:
    gpu = get_gpu_stats()
    return JSONResponse(
        {
            "ok": True,
            "model_id": STATE["model_id"],
            "model_status": STATE["model_status"],
            "model_loaded": STATE["model_status"] == "ready",
            "load_message": STATE["load_message"],
            "load_seconds": STATE["load_seconds"],
            "error": STATE["error"],
            "busy": _is_busy(),
            "gpu": gpu["gpu"],
            "vram_total_gb": gpu["vram_total_gb"],
            "vram_allocated_gb": gpu["vram_allocated_gb"],
        }
    )


@app.get("/api/history")
def api_history() -> JSONResponse:
    items = [item for item in load_history() if (OUT_DIR / item["filename"]).is_file()]
    return JSONResponse({"items": items})


@app.get("/api/images/{filename}")
def api_image(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    fpath = OUT_DIR / safe_name
    if not fpath.is_file():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(fpath, media_type="image/png", filename=safe_name)


@app.get("/api/jobs")
def api_jobs_list() -> JSONResponse:
    with JOBS_LOCK:
        items = []
        for j in JOBS.values():
            snap = dict(j)
            if snap.get("status") == "running" and snap.get("started_at"):
                snap["elapsed"] = round(time.time() - snap["started_at"], 1)
            items.append(snap)
    items.sort(key=lambda x: x.get("created_ts", 0), reverse=True)
    return JSONResponse({"items": items[:30]})


@app.get("/api/jobs/{job_id}")
def api_job(job_id: str) -> JSONResponse:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        snap = dict(job)
    if snap["status"] == "running" and snap.get("started_at"):
        snap["elapsed"] = round(time.time() - snap["started_at"], 1)
    return JSONResponse(snap)


def _enqueue_job(
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    aspect_ratio: str,
    steps: int,
    seed: int,
    true_cfg_scale: float,
    rgba_mode: bool,
    ref_images: list[Image.Image],
) -> dict[str, Any]:
    if not prompt.strip():
        raise HTTPException(status_code=400, detail="提示词不能为空")
    if STATE["model_status"] != "ready":
        raise HTTPException(status_code=503, detail=f"模型尚未加载完成: {STATE['load_message']}")

    if width > 0 and height > 0:
        w, h = align_dim(width), align_dim(height)
    elif ref_images and width <= 0 and height <= 0:
        w, h = None, None
    else:
        w, h = ASPECT_PRESETS.get(aspect_ratio, (1024, 1024))

    steps_c = max(4, min(80, int(steps)))
    actual_seed = random.randint(0, MAX_SEED) if seed < 0 else int(seed) % MAX_SEED
    cfg_val = max(1.0, min(15.0, float(true_cfg_scale)))

    job_id = uuid.uuid4().hex
    with JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "prompt": prompt.strip(),
            "status": "queued",
            "step": 0,
            "total_steps": steps_c,
            "elapsed": 0.0,
            "created_ts": time.time(),
            "message": "任务已提交，准备推理 ...",
            "seed": actual_seed,
            "asset_id": "",
            "result": None,
            "error": None,
        }

    threading.Thread(
        target=run_generation_job,
        args=(job_id, prompt, negative_prompt, w, h, steps_c, actual_seed, cfg_val, rgba_mode, ref_images),
        daemon=True,
    ).start()
    return {"job_id": job_id, "status": "queued", "seed": actual_seed}


@app.post("/api/generate")
async def api_generate(
    prompt: str = Form(...),
    negative_prompt: str = Form(""),
    width: int = Form(0),
    height: int = Form(0),
    steps: int = Form(40),
    seed: int = Form(-1),
    true_cfg_scale: float = Form(1.0),
    rgba_mode: bool = Form(False),
    files: list[UploadFile] = File(default=[]),
) -> JSONResponse:
    ref_images: list[Image.Image] = []
    for f in files[:MAX_REF_IMAGES]:
        raw = await f.read()
        if not raw:
            continue
        img = Image.open(io.BytesIO(raw))
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGBA" if "A" in img.getbands() else "RGB")
        ref_images.append(img.copy())
    return JSONResponse(
        _enqueue_job(prompt, negative_prompt, width, height, "1:1", steps, seed, true_cfg_scale, rgba_mode, ref_images)
    )


@app.post("/api/generate_json")
async def api_generate_json(body: GenerateJsonReq) -> JSONResponse:
    ref_images: list[Image.Image] = []
    for r in body.ref_images[:MAX_REF_IMAGES]:
        raw = base64.b64decode(r.data_b64)
        img = Image.open(io.BytesIO(raw))
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGBA" if "A" in img.getbands() else "RGB")
        ref_images.append(img.copy())
    return JSONResponse(
        _enqueue_job(
            body.prompt,
            body.negative_prompt,
            body.width,
            body.height,
            body.aspect_ratio,
            body.steps,
            body.seed,
            body.cfg_scale,
            body.transparent,
            ref_images,
        )
    )


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Qwen-Image-2.1 · Colab Hub Studio</title>
<style>
:root{--bg:#0c0e14;--panel:#141822;--panel2:#1b2130;--border:#283044;--text:#eef2ff;--muted:#94a3b8;--accent:#6366f1;--ok:#22c55e;--warn:#f59e0b;--err:#ef4444;}
*{box-sizing:border-box;}
body{margin:0;background:var(--bg);color:var(--text);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;}
header{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:12px 20px;border-bottom:1px solid var(--border);background:rgba(20,24,34,.94);position:sticky;top:0;z-index:20;flex-wrap:wrap;}
.brand{display:flex;align-items:center;gap:10px;font-weight:700;font-size:16px;}
.badge{font-size:11px;font-weight:600;padding:3px 8px;border-radius:999px;background:rgba(99,102,241,.18);color:#c7d2fe;border:1px solid rgba(99,102,241,.35);}
.dot{width:8px;height:8px;border-radius:50%;display:inline-block;margin-right:5px;background:var(--warn);}
.dot.ready{background:var(--ok);box-shadow:0 0 8px var(--ok);}
.dot.error{background:var(--err);}
main{display:grid;grid-template-columns:420px 1fr;gap:18px;padding:18px 20px;max-width:1700px;margin:0 auto;}
@media (max-width:1024px){main{grid-template-columns:1fr;}}
.card{background:var(--panel);border:1px solid var(--border);border-radius:14px;padding:16px;display:flex;flex-direction:column;gap:13px;}
label{display:block;font-size:12px;font-weight:600;color:#cbd5e1;margin-bottom:5px;}
textarea,input[type="text"],input[type="number"],select{width:100%;background:var(--panel2);color:var(--text);border:1px solid var(--border);border-radius:10px;padding:9px 11px;font-size:13px;outline:none;font-family:inherit;}
textarea{resize:vertical;min-height:110px;line-height:1.5;}
.row{display:grid;grid-template-columns:1fr 1fr;gap:10px;}
.row3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;}
.btn{display:inline-flex;align-items:center;justify-content:center;gap:6px;border:1px solid var(--border);border-radius:10px;padding:10px 14px;font-size:13px;font-weight:600;cursor:pointer;background:var(--panel2);color:var(--text);text-decoration:none;}
.btn-primary{background:linear-gradient(135deg,#6366f1,#4f46e5);border-color:transparent;color:#fff;width:100%;}
.btn-primary:disabled{opacity:.5;cursor:not-allowed;}
.dropzone{border:1.5px dashed #39445f;border-radius:10px;padding:12px;text-align:center;background:rgba(27,33,48,.55);cursor:pointer;font-size:12px;color:var(--muted);}
.ref-grid{display:grid;grid-template-columns:repeat(5,1fr);gap:6px;margin-top:8px;}
.ref-item{position:relative;aspect-ratio:1;border-radius:8px;overflow:hidden;border:1px solid var(--border);}
.ref-item img{width:100%;height:100%;object-fit:cover;}
.ref-del{position:absolute;right:3px;top:3px;width:18px;height:18px;border:none;border-radius:50%;background:rgba(239,68,68,.9);color:#fff;font-size:11px;cursor:pointer;}
.canvas-box{min-height:520px;border-radius:14px;border:1px solid var(--border);background:#090c12;display:flex;align-items:center;justify-content:center;padding:16px;overflow:hidden;}
.canvas-box.checker{background-image:linear-gradient(45deg,#252d3f 25%,transparent 25%),linear-gradient(-45deg,#252d3f 25%,transparent 25%),linear-gradient(45deg,transparent 75%,#252d3f 75%),linear-gradient(-45deg,transparent 75%,#252d3f 75%);background-size:24px 24px;background-position:0 0,0 12px,12px -12px,-12px 0;}
.canvas-box img{max-width:100%;max-height:72vh;border-radius:10px;}
.bar{height:7px;border-radius:999px;background:var(--panel2);overflow:hidden;border:1px solid var(--border);}
.bar>div{height:100%;width:0%;background:linear-gradient(90deg,#6366f1,#22d3ee);transition:width .25s;}
.hist{display:flex;gap:10px;overflow-x:auto;padding-bottom:6px;}
.hist img{width:96px;height:96px;object-fit:cover;border-radius:8px;border:1.5px solid var(--border);cursor:pointer;}
.err{color:#fca5a5;font-size:12px;background:rgba(239,68,68,.12);border:1px solid rgba(239,68,68,.35);padding:8px 10px;border-radius:8px;display:none;}
</style>
</head>
<body>
<header>
  <div class="brand">
    <a class="btn" href="/" style="padding:5px 10px;font-size:12px;">← Colab Hub</a>
    <span>🎨 Qwen-Image-2.1 工作台</span>
    <span class="badge">100% 无损 PNG · 自动入云盘</span>
  </div>
  <div style="font-size:12px;color:var(--muted);display:flex;gap:12px;align-items:center;">
    <span><i id="dot" class="dot"></i><b id="stText">连接中...</b></span>
    <span id="gpuText">GPU: -</span>
  </div>
</header>
<main>
  <section class="card">
    <div>
      <label>提示词 Prompt（支持中英文精准文字排版 & 多图编辑）</label>
      <textarea id="prompt" placeholder="描述画面细节或参考图修改要求..."></textarea>
    </div>
    <label style="display:flex;align-items:center;justify-content:space-between;background:var(--panel2);padding:9px 12px;border-radius:10px;border:1px solid var(--border);margin:0;">
      <span>原生透明背景 (RGBA)</span>
      <input id="rgbaMode" type="checkbox" style="width:17px;height:17px;"/>
    </label>
    <div>
      <label>参考图（可选，最多 10 张，留空为文生图）</label>
      <div id="dropzone" class="dropzone" onclick="document.getElementById('fileInput').click()">点击选择参考图</div>
      <input id="fileInput" type="file" accept="image/*" multiple style="display:none;"/>
      <div id="refGrid" class="ref-grid"></div>
    </div>
    <div>
      <label>分辨率预设</label>
      <select id="sizePreset">
        <option value="1024x1024">1K · 1024 × 1024 (1:1)</option>
        <option value="1344x768" selected>1K · 1344 × 768 (16:9)</option>
        <option value="768x1344">1K · 768 × 1344 (9:16)</option>
        <option value="2048x2048">2K · 2048 × 2048 (1:1)</option>
        <option value="2752x1536">2K · 2752 × 1536 (16:9)</option>
        <option value="1536x2752">2K · 1536 × 2752 (9:16)</option>
        <option value="auto">编辑模式：自动跟随原图</option>
      </select>
    </div>
    <div class="row3">
      <div><label>步数 Steps</label><input id="steps" type="number" value="40" min="4" max="80"/></div>
      <div><label>CFG</label><input id="cfg" type="number" value="4.0" step="0.5" min="1" max="15"/></div>
      <div><label>Seed (-1随机)</label><input id="seed" type="number" value="-1"/></div>
    </div>
    <div>
      <label>负向提示词（可选）</label>
      <input id="negPrompt" type="text" placeholder="可选，留空即可"/>
    </div>
    <button id="genBtn" class="btn btn-primary" onclick="submitGen()">✨ 生成无损原图</button>
    <div id="progWrap" style="display:none;">
      <div class="bar"><div id="progFill"></div></div>
      <div style="font-size:12px;color:var(--muted);margin-top:5px;" id="progText">准备中...</div>
    </div>
    <div id="errBox" class="err"></div>
  </section>

  <section style="display:flex;flex-direction:column;gap:14px;">
    <div id="canvasBox" class="canvas-box">
      <div style="color:var(--muted);text-align:center;">输入提示词并点击生成，结果将在此无损预览并自动归档至 Google Drive。</div>
    </div>
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
      <span id="metaText" style="font-size:12px;color:var(--muted);"></span>
      <div style="display:flex;gap:8px;">
        <a id="dlBtn" class="btn" style="display:none;" download>⬇ 下载无损 PNG</a>
      </div>
    </div>
    <div class="card">
      <label style="margin:0;">本次会话历史（全部作品可在 Colab Hub ☁️ 云盘作品库查看）</label>
      <div id="hist" class="hist"></div>
    </div>
  </section>
</main>
<script>
// Ensure trailing slash so relative api/* paths resolve under /app/qwen-image-21/
if(!location.pathname.endsWith('/')) history.replaceState(null,'',location.pathname+'/');
let refFiles = [];

document.getElementById('fileInput').addEventListener('change', e => {
  for(const f of e.target.files){ if(refFiles.length < 10) refFiles.push(f); }
  e.target.value = '';
  renderRefs();
});
function renderRefs(){
  const g = document.getElementById('refGrid');
  g.innerHTML = '';
  refFiles.forEach((f, idx) => {
    const d = document.createElement('div'); d.className='ref-item';
    const img = document.createElement('img'); img.src = URL.createObjectURL(f);
    const b = document.createElement('button'); b.className='ref-del'; b.textContent='×';
    b.onclick = () => { refFiles.splice(idx,1); renderRefs(); };
    d.append(img, b); g.append(d);
  });
}

async function pollHealth(){
  try {
    const r = await fetch('api/health'); const d = await r.json();
    const dot = document.getElementById('dot');
    dot.className = 'dot ' + (d.model_status === 'ready' ? 'ready' : d.model_status === 'error' ? 'error' : '');
    document.getElementById('stText').textContent = d.load_message || d.model_status;
    document.getElementById('gpuText').textContent = `GPU: ${d.gpu || '-'} (${d.vram_allocated_gb || 0}/${d.vram_total_gb || 0}G)`;
    document.getElementById('genBtn').disabled = d.model_status !== 'ready' || Boolean(activeJobId);
  } catch {}
}

async function loadHistory(){
  try {
    const r = await fetch('api/history'); const d = await r.json();
    const h = document.getElementById('hist');
    h.innerHTML = (d.items || []).map(it => `<img src="${it.image_url}" title="${it.prompt}" onclick='showResult(${JSON.stringify(it)})'/>`).join('');
  } catch {}
}

function showResult(it){
  const box = document.getElementById('canvasBox');
  box.classList.toggle('checker', Boolean(it.has_alpha));
  box.innerHTML = `<img src="${it.image_url}"/>`;
  document.getElementById('metaText').textContent = `${it.width}×${it.height} · ${it.mode} · seed=${it.seed} · ${it.elapsed}s` + (it.asset_id ? ` · Drive ID: ${it.asset_id}` : '');
  const dl = document.getElementById('dlBtn');
  dl.href = it.image_url; dl.download = it.filename; dl.style.display = 'inline-flex';
}

let activeJobId = null;

async function pollJobsState(){
  try {
    const r = await fetch('api/jobs'); const d = await r.json();
    const items = d.items || [];
    const running = items.find(j => j.status === 'running' || j.status === 'queued');
    if(running){
      activeJobId = running.job_id;
      document.getElementById('genBtn').disabled = true;
      document.getElementById('progWrap').style.display = 'block';
      const pct = running.total_steps ? Math.round((running.step / running.total_steps) * 100) : 10;
      document.getElementById('progFill').style.width = Math.max(8, pct) + '%';
      document.getElementById('progText').textContent = `${running.message} (${running.elapsed}s)`;
      return;
    }
    if(activeJobId){
      const fin = items.find(j => j.job_id === activeJobId);
      activeJobId = null;
      document.getElementById('genBtn').disabled = false;
      if(fin){
        if(fin.status === 'done' && fin.result){
          document.getElementById('progFill').style.width = '100%';
          document.getElementById('progText').textContent = `${fin.message}`;
          showResult(fin.result);
          loadHistory();
        } else if(fin.status === 'error'){
          const err = document.getElementById('errBox');
          err.textContent = fin.error || '生成失败';
          err.style.display = 'block';
        }
      }
    }
  } catch {}
}

async function submitGen(){
  const err = document.getElementById('errBox'); err.style.display='none';
  const prompt = document.getElementById('prompt').value.trim();
  if(!prompt){ err.textContent='请输入提示词'; err.style.display='block'; return; }

  const preset = document.getElementById('sizePreset').value;
  let w=0, h=0;
  if(preset.includes('x')){ const p = preset.split('x'); w=Number(p[0]); h=Number(p[1]); }

  const fd = new FormData();
  fd.append('prompt', prompt);
  fd.append('negative_prompt', document.getElementById('negPrompt').value);
  fd.append('width', String(w)); fd.append('height', String(h));
  fd.append('steps', document.getElementById('steps').value);
  fd.append('true_cfg_scale', document.getElementById('cfg').value);
  fd.append('seed', document.getElementById('seed').value);
  fd.append('rgba_mode', document.getElementById('rgbaMode').checked ? 'true' : 'false');
  refFiles.forEach(f => fd.append('files', f));

  const btn = document.getElementById('genBtn'); btn.disabled = true;
  document.getElementById('progWrap').style.display = 'block';
  document.getElementById('progFill').style.width = '5%';
  document.getElementById('progText').textContent = '已提交任务...';

  try {
    const r = await fetch('api/generate', {method:'POST', body: fd});
    const d = await r.json();
    if(!r.ok) throw new Error(d.detail || '提交失败');
    activeJobId = d.job_id;
    await pollJobsState();
  } catch(e){
    err.textContent = e.message; err.style.display = 'block';
    btn.disabled = false;
  }
}

pollHealth(); loadHistory(); pollJobsState();
setInterval(pollHealth, 3500);
setInterval(pollJobsState, 1500);
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(INDEX_HTML)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="info")
