"""ComfyUI workflow builders for MiniMax H3 (h3-t2v, h3-fl2v, h3-r2v, h3-lipsync)."""

from __future__ import annotations

import math
import random
import re
from typing import Any

COMFYUI_COMMIT = "4ac1c173afd42f1141dcebace42d8091998d3b8c"

ASPECTS: dict[str, tuple[int, int]] = {
    "16:9": (1344, 768),
    "9:16": (768, 1344),
    "1:1": (1024, 1024),
}

MODEL_FILENAMES: dict[str, str] = {
    "encoder": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "video_vae": "minimax_h3_video_vae_int8_convrot.safetensors",
    "audio_vae": "minimax_h3_audio_vae_fp32.safetensors",
    "fl2va": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    "fl2v_turbo": "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
    "ref2va": "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
    "ref2v_turbo": "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
}

MODE_REQUIRED_PACKAGES: dict[str, list[str]] = {
    "h3-t2v": ["h3-common", "h3-fl2v"],
    "h3-fl2v": ["h3-common", "h3-fl2v"],
    "h3-r2v": ["h3-common", "h3-ref2v"],
    "h3-lipsync": ["h3-common", "h3-ref2v"],
}

LICENSE_NOTICE = (
    "提醒：MiniMax H3 Community License 对美国、英国、韩国及欧盟地区存在使用限制说明。"
    "本界面仅作提醒而不阻断生成，请自行确认符合许可证要求。"
)


def h3_frames(seconds: float) -> int:
    """MiniMax H3 uses a 17k+5 frame grid at 24 fps (e.g. 5s -> 124 frames)."""
    sec = max(3.0, min(15.0, float(seconds)))
    frames = round(sec * 24)
    return 17 * max(1, math.ceil((frames - 5) / 17)) + 5


def convert_reference_tags(prompt: str, image_count: int = 0, audio_count: int = 0) -> str:
    """Convert @图片N/@图N/@imageN -> <Picture N> and @音频N/@audioN -> <Audio N>."""
    pattern = re.compile(r"@(图片|图|image|音频|audio)\s*(\d+)", re.IGNORECASE)

    def _repl(match: re.Match[str]) -> str:
        word = match.group(1)
        n = int(match.group(2))
        is_audio = bool(re.search(r"音频|audio", word, re.IGNORECASE))
        limit = audio_count if is_audio else image_count
        if n < 1 or n > limit:
            kind_cn = "音频" if is_audio else "图片"
            raise ValueError(f"提示词引用了 @{kind_cn}{n}，但仅提供了 {limit} 个{kind_cn}")
        return f"<Audio {n}>" if is_audio else f"<Picture {n}>"

    return pattern.sub(_repl, prompt)


def _base_loaders(model_key: str, lora_key: str, turbo: bool) -> dict[str, Any]:
    graph: dict[str, Any] = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": MODEL_FILENAMES[model_key], "weight_dtype": "default"},
        },
        "3": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": MODEL_FILENAMES["encoder"], "type": "minimax", "device": "default"},
        },
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": MODEL_FILENAMES["video_vae"]}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": MODEL_FILENAMES["audio_vae"]}},
    }
    if turbo:
        graph["2"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": ["1", 0], "lora_name": MODEL_FILENAMES[lora_key], "strength_model": 1.0},
        }
    return graph


def _attach_sampler(graph: dict[str, Any], cond_ref: list[Any], turbo: bool, seed: int) -> dict[str, Any]:
    model_ref = ["2", 0] if turbo else ["1", 0]
    graph.update(
        {
            "7": {"class_type": "BasicGuider", "inputs": {"model": model_ref, "conditioning": cond_ref}},
            "8": {
                "class_type": "BasicScheduler",
                "inputs": {"model": model_ref, "scheduler": "simple", "steps": 4 if turbo else 20, "denoise": 1.0},
            },
            "9": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
            "10": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
            "11": {
                "class_type": "SamplerCustomAdvanced",
                "inputs": {
                    "noise": ["10", 0],
                    "guider": ["7", 0],
                    "sampler": ["9", 0],
                    "sigmas": ["8", 0],
                    "latent_image": ["6", 1],
                },
            },
            "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["4", 0]}},
            "13": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["11", 0], "vae": ["5", 0]}},
            "14": {"class_type": "CreateVideo", "inputs": {"images": ["12", 0], "fps": 24, "audio": ["13", 0]}},
            "15": {
                "class_type": "SaveVideo",
                "inputs": {
                    "video": ["14", 0],
                    "filename_prefix": "video/hub_h3",
                    "format": "auto",
                    "format.codec": "auto",
                },
            },
        }
    )
    return graph


def build_h3_graph(
    *,
    mode: str,
    prompt: str,
    duration_sec: float = 5.0,
    aspect_ratio: str = "16:9",
    seed: int = -1,
    turbo: bool = True,
    first_frame_name: str = "",
    last_frame_name: str = "",
    ref_image_names: list[str] | None = None,
    ref_audio_names: list[str] | None = None,
    drive_audio_name: str = "",
) -> tuple[dict[str, Any], int, int]:
    """Build a verified ComfyUI prompt graph for MiniMax H3. Returns (graph, actual_seed, num_frames)."""
    if mode not in MODE_REQUIRED_PACKAGES:
        raise ValueError(f"Unsupported mode '{mode}'. Choose from: {list(MODE_REQUIRED_PACKAGES.keys())}")
    clean_prompt = (prompt or "").strip()
    if not clean_prompt or len(clean_prompt) > 6000:
        raise ValueError("提示词不能为空且需在 6000 字以内")
    if aspect_ratio not in ASPECTS:
        raise ValueError(f"画幅仅支持 {list(ASPECTS.keys())}")

    width, height = ASPECTS[aspect_ratio]
    length = h3_frames(duration_sec)
    actual_seed = random.randint(0, 2**32 - 1) if seed < 0 else (int(seed) % (2**32))

    if mode == "h3-t2v":
        graph = _base_loaders("fl2va", "fl2v_turbo", True)
        graph["6"] = {
            "class_type": "MiniMaxH3ImageToVideo",
            "inputs": {
                "clip": ["3", 0],
                "vae": ["4", 0],
                "prompt": clean_prompt,
                "width": width,
                "height": height,
                "length": length,
            },
        }
        return _attach_sampler(graph, ["6", 0], True, actual_seed), actual_seed, length

    if mode == "h3-fl2v":
        if not first_frame_name:
            raise ValueError("h3-fl2v 模式需要提供首帧图片 (first_frame)")
        img_count = 2 if last_frame_name else 1
        tagged_prompt = convert_reference_tags(clean_prompt, image_count=img_count, audio_count=0)
        graph = _base_loaders("fl2va", "fl2v_turbo", True)
        graph["20"] = {"class_type": "LoadImage", "inputs": {"image": first_frame_name}}
        node6_inputs: dict[str, Any] = {
            "clip": ["3", 0],
            "vae": ["4", 0],
            "prompt": tagged_prompt,
            "width": width,
            "height": height,
            "length": length,
            "first_frame": ["20", 0],
        }
        if last_frame_name:
            graph["21"] = {"class_type": "LoadImage", "inputs": {"image": last_frame_name}}
            node6_inputs["last_frame"] = ["21", 0]
        graph["6"] = {"class_type": "MiniMaxH3ImageToVideo", "inputs": node6_inputs}
        return _attach_sampler(graph, ["6", 0], True, actual_seed), actual_seed, length

    # h3-r2v and h3-lipsync share ref2va backbone
    imgs = list(ref_image_names or [])
    auds = list(ref_audio_names or [])
    if not (1 <= len(imgs) <= 9):
        raise ValueError(f"{mode} 需要 1 到 9 张参考图")
    if mode == "h3-lipsync":
        if not drive_audio_name:
            raise ValueError("h3-lipsync 模式需要提供驱动台词音频")
        tagged_prompt = convert_reference_tags(clean_prompt, image_count=len(imgs), audio_count=0)
        eff_turbo = True
    else:
        if len(auds) > 3:
            raise ValueError("h3-r2v 最多支持 3 段声音参考")
        tagged_prompt = convert_reference_tags(clean_prompt, image_count=len(imgs), audio_count=len(auds))
        eff_turbo = bool(turbo)

    graph = _base_loaders("ref2va", "ref2v_turbo", eff_turbo)
    refs: dict[str, Any] = {}
    for idx, name in enumerate(imgs):
        nid = str(30 + idx)
        graph[nid] = {"class_type": "LoadImage", "inputs": {"image": name}}
        refs[f"ref_images.ref_image_{idx}"] = [nid, 0]

    if mode == "h3-r2v":
        for idx, name in enumerate(auds):
            nid = str(40 + idx)
            graph[nid] = {"class_type": "LoadAudio", "inputs": {"audio": name}}
            refs[f"ref_audios.ref_audio_{idx}"] = [nid, 0]

    graph["6"] = {
        "class_type": "MiniMaxH3ReferenceToVideo",
        "inputs": {
            "clip": ["3", 0],
            "vae": ["4", 0],
            "audio_vae": ["5", 0],
            "prompt": tagged_prompt,
            "width": width,
            "height": height,
            "length": length,
            "ref_image_size": "match",
            **refs,
        },
    }
    cond_ref: list[Any] = ["6", 0]
    if mode == "h3-lipsync":
        graph["45"] = {"class_type": "LoadAudio", "inputs": {"audio": drive_audio_name}}
        graph["16"] = {
            "class_type": "MiniMaxH3AddGuide",
            "inputs": {
                "positive": ["6", 0],
                "latent": ["6", 1],
                "vae": ["4", 0],
                "audio_vae": ["5", 0],
                "audio": ["45", 0],
                "frame_idx": 0,
            },
        }
        cond_ref = ["16", 0]

    return _attach_sampler(graph, cond_ref, eff_turbo, actual_seed), actual_seed, length
