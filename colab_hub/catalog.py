"""Built-in catalog of Colab Hub applications and downloadable model packages."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ModelFileSpec:
    repo_id: str
    filename: str
    size_bytes: int = 0
    subdir: str = ""
    revision: str = "main"


@dataclass(frozen=True)
class ModelPackageSpec:
    id: str
    name: str
    description: str
    kind: str  # "hf_snapshot" | "hf_files" | "url" | "drive"
    approx_gb: float
    app_slug: str
    repo_id: str = ""
    revision: str = "main"
    allow_patterns: list[str] = field(default_factory=list)
    files: list[ModelFileSpec] = field(default_factory=list)
    url: str = ""
    target_subdir: str = ""
    save_to_drive_default: bool = False
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "kind": self.kind,
            "approx_gb": self.approx_gb,
            "app_slug": self.app_slug,
            "repo_id": self.repo_id,
            "revision": self.revision,
            "allow_patterns": list(self.allow_patterns),
            "files": [
                {
                    "repo_id": f.repo_id,
                    "filename": f.filename,
                    "size_bytes": f.size_bytes,
                    "subdir": f.subdir,
                    "revision": f.revision,
                }
                for f in self.files
            ],
            "url": self.url,
            "target_subdir": self.target_subdir,
            "save_to_drive_default": self.save_to_drive_default,
            "tags": list(self.tags),
        }


@dataclass(frozen=True)
class AppSpec:
    slug: str
    name: str
    description: str
    port: int
    vram_gb: float
    app_dir: str  # relative to repo root
    entrypoint: str  # python file inside app_dir
    venv_name: str
    health_path: str = "/api/health"
    idle_unload_minutes: int = 45
    exclusive_gpu: bool = False
    required_packages: list[str] = field(default_factory=list)
    optional_packages: list[str] = field(default_factory=list)
    extra_pip: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    license_notice: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "slug": self.slug,
            "name": self.name,
            "description": self.description,
            "port": self.port,
            "vram_gb": self.vram_gb,
            "app_dir": self.app_dir,
            "entrypoint": self.entrypoint,
            "venv_name": self.venv_name,
            "health_path": self.health_path,
            "idle_unload_minutes": self.idle_unload_minutes,
            "exclusive_gpu": self.exclusive_gpu,
            "required_packages": list(self.required_packages),
            "optional_packages": list(self.optional_packages),
            "tags": list(self.tags),
            "license_notice": self.license_notice,
        }


H3_REPO = "Comfy-Org/MiniMax-H3"

BUILTIN_PACKAGES: dict[str, ModelPackageSpec] = {
    "qwen-image-21": ModelPackageSpec(
        id="qwen-image-21",
        name="Qwen-Image-2.1 (全量 BF16)",
        description="通义千问图像生成与多图编辑统一模型（7B DiT + Qwen3-VL，支持 2K 与原生 RGBA 透明图）",
        kind="hf_snapshot",
        approx_gb=47.4,
        app_slug="qwen-image-21",
        repo_id="Qwen/Qwen-Image-2.1",
        tags=["image", "t2i", "edit", "rgba", "default"],
    ),
    "h3-common": ModelPackageSpec(
        id="h3-common",
        name="MiniMax H3 公共底座 (Text Encoder + Video/Audio VAE)",
        description="MiniMax H3 所有视频工作流必需的共享编码器与音视频 VAE（qwen3vl_32b_nvfp4 + VAE）",
        kind="hf_files",
        approx_gb=19.1,
        app_slug="minimax-h3",
        repo_id=H3_REPO,
        target_subdir="comfy_models",
        files=[
            ModelFileSpec(
                H3_REPO,
                "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                15687142551,
                "text_encoders",
            ),
            ModelFileSpec(
                H3_REPO,
                "vae/minimax_h3_video_vae_int8_convrot.safetensors",
                2811065184,
                "vae",
            ),
            ModelFileSpec(
                H3_REPO,
                "vae/minimax_h3_audio_vae_fp32.safetensors",
                605254808,
                "vae",
            ),
        ],
        tags=["video", "h3", "required-for-h3"],
    ),
    "h3-fl2v": ModelPackageSpec(
        id="h3-fl2v",
        name="MiniMax H3 文生/首尾帧视频包 (fl2va + Turbo LoRA)",
        description="用于 h3-t2v（文生视频）与 h3-fl2v（首帧 / 首尾帧视频生成），768p 24fps 带原生音频",
        kind="hf_files",
        approx_gb=23.0,
        app_slug="minimax-h3",
        repo_id=H3_REPO,
        target_subdir="comfy_models",
        files=[
            ModelFileSpec(
                H3_REPO,
                "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                20970379616,
                "diffusion_models",
            ),
            ModelFileSpec(
                H3_REPO,
                "loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
                1956192992,
                "loras",
            ),
        ],
        tags=["video", "h3", "fl2v", "t2v"],
    ),
    "h3-ref2v": ModelPackageSpec(
        id="h3-ref2v",
        name="MiniMax H3 参考/对口型视频包 (ref2va + Turbo LoRA)",
        description="用于 h3-r2v（1–9 参考图 + 音色参考对话视频）与 h3-lipsync（音频驱动对口型）",
        kind="hf_files",
        approx_gb=23.0,
        app_slug="minimax-h3",
        repo_id=H3_REPO,
        target_subdir="comfy_models",
        files=[
            ModelFileSpec(
                H3_REPO,
                "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
                20970379616,
                "diffusion_models",
            ),
            ModelFileSpec(
                H3_REPO,
                "loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
                1956193000,
                "loras",
            ),
        ],
        tags=["video", "h3", "r2v", "lipsync"],
    ),
}

BUILTIN_APPS: dict[str, AppSpec] = {
    "qwen-image-21": AppSpec(
        slug="qwen-image-21",
        name="Qwen-Image-2.1 生图工作台",
        description="文生图、多图参考编辑（最多 10 张）、原生透明 RGBA 输出，100% 无损 PNG 自动持久化至云盘",
        port=18001,
        vram_gb=32.0,
        app_dir="apps/qwen_image_21",
        entrypoint="server.py",
        venv_name="qwen-image-21",
        idle_unload_minutes=45,
        required_packages=["qwen-image-21"],
        tags=["image", "t2i", "edit", "rgba"],
    ),
    "minimax-h3": AppSpec(
        slug="minimax-h3",
        name="MiniMax H3 视频工作台",
        description="768p 24fps 带原生音视频生成：支持首尾帧 (fl2v)、参考生视频 (r2v)、音频对口型 (lipsync) 与文生视频 (t2v)",
        port=18002,
        vram_gb=60.0,
        app_dir="apps/minimax_h3",
        entrypoint="server.py",
        venv_name="minimax-h3",
        idle_unload_minutes=30,
        required_packages=["h3-common"],
        optional_packages=["h3-fl2v", "h3-ref2v"],
        tags=["video", "audio", "comfyui", "lipsync"],
        license_notice="MiniMax H3 Community License 对美国、英国、韩国及欧盟地区存在使用范围说明，请确认符合许可证要求后使用。",
    ),
}


def load_catalog(
    drive_config_dir: Path | None = None,
) -> tuple[dict[str, AppSpec], dict[str, ModelPackageSpec]]:
    """Return built-in apps & model packages merged with optional Drive user extensions."""
    apps = dict(BUILTIN_APPS)
    packages = dict(BUILTIN_PACKAGES)

    if drive_config_dir and drive_config_dir.is_dir():
        extra_models = drive_config_dir / "models.yaml"
        if extra_models.is_file():
            try:
                raw = yaml.safe_load(extra_models.read_text(encoding="utf-8")) or {}
                for item in raw.get("packages", []) or []:
                    if not isinstance(item, dict) or not item.get("id"):
                        continue
                    files = [ModelFileSpec(**f) for f in (item.get("files") or [])]
                    pkg = ModelPackageSpec(
                        id=str(item["id"]),
                        name=str(item.get("name", item["id"])),
                        description=str(item.get("description", "")),
                        kind=str(item.get("kind", "hf_snapshot")),
                        approx_gb=float(item.get("approx_gb", 0.0)),
                        app_slug=str(item.get("app_slug", "custom")),
                        repo_id=str(item.get("repo_id", "")),
                        revision=str(item.get("revision", "main")),
                        allow_patterns=list(item.get("allow_patterns") or []),
                        files=files,
                        url=str(item.get("url", "")),
                        target_subdir=str(item.get("target_subdir", "")),
                        save_to_drive_default=bool(item.get("save_to_drive_default", False)),
                        tags=list(item.get("tags") or []),
                    )
                    packages[pkg.id] = pkg
            except Exception:
                pass

        extra_apps = drive_config_dir / "apps.yaml"
        if extra_apps.is_file():
            try:
                raw = yaml.safe_load(extra_apps.read_text(encoding="utf-8")) or {}
                for item in raw.get("apps", []) or []:
                    if not isinstance(item, dict) or not item.get("slug"):
                        continue
                    app = AppSpec(
                        slug=str(item["slug"]),
                        name=str(item.get("name", item["slug"])),
                        description=str(item.get("description", "")),
                        port=int(item.get("port", 18050)),
                        vram_gb=float(item.get("vram_gb", 16.0)),
                        app_dir=str(item.get("app_dir", "")),
                        entrypoint=str(item.get("entrypoint", "server.py")),
                        venv_name=str(item.get("venv_name", item["slug"])),
                        health_path=str(item.get("health_path", "/api/health")),
                        idle_unload_minutes=int(item.get("idle_unload_minutes", 45)),
                        exclusive_gpu=bool(item.get("exclusive_gpu", False)),
                        required_packages=list(item.get("required_packages") or []),
                        optional_packages=list(item.get("optional_packages") or []),
                        tags=list(item.get("tags") or []),
                        license_notice=str(item.get("license_notice", "")),
                    )
                    apps[app.slug] = app
            except Exception:
                pass

    return apps, packages
