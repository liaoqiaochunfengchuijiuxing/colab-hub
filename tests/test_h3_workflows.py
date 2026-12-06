"""Tests for MiniMax H3 ComfyUI workflow graph generation (t2v, fl2v, r2v, lipsync)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_WF_PATH = Path(__file__).resolve().parent.parent / "apps" / "minimax_h3" / "workflows.py"
_SPEC = importlib.util.spec_from_file_location("minimax_h3_workflows", _WF_PATH)
assert _SPEC and _SPEC.loader
wf = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(wf)


def test_h3_frame_grid_and_reference_tags() -> None:
    assert wf.h3_frames(5) == 124
    assert wf.h3_frames(3) == 73
    assert wf.h3_frames(10) == 243

    tagged = wf.convert_reference_tags("让 @图片1 和 @图2 在雨夜交谈，使用 @音频1 的音色", image_count=2, audio_count=1)
    assert tagged == "让 <Picture 1> 和 <Picture 2> 在雨夜交谈，使用 <Audio 1> 的音色"

    with pytest.raises(ValueError):
        wf.convert_reference_tags("使用 @图片3", image_count=2, audio_count=0)


def test_h3_all_four_workflow_graphs() -> None:
    # 1. h3-t2v
    g_t2v, seed, frames = wf.build_h3_graph(mode="h3-t2v", prompt="rainy neon city", duration_sec=5, seed=42)
    assert seed == 42 and frames == 124
    assert g_t2v["1"]["inputs"]["unet_name"] == wf.MODEL_FILENAMES["fl2va"]
    assert g_t2v["2"]["class_type"] == "LoraLoaderModelOnly"
    assert g_t2v["6"]["class_type"] == "MiniMaxH3ImageToVideo"
    assert g_t2v["14"]["inputs"]["fps"] == 24
    assert g_t2v["15"]["class_type"] == "SaveVideo"

    # 2. h3-fl2v
    g_fl2v, _, _ = wf.build_h3_graph(
        mode="h3-fl2v",
        prompt="从 @图片1 平滑过渡到 @图片2",
        first_frame_name="a.png",
        last_frame_name="b.png",
        aspect_ratio="9:16",
    )
    assert g_fl2v["6"]["inputs"]["width"] == 768
    assert g_fl2v["6"]["inputs"]["height"] == 1344
    assert g_fl2v["6"]["inputs"]["first_frame"] == ["20", 0]
    assert g_fl2v["6"]["inputs"]["last_frame"] == ["21", 0]
    assert "<Picture 1>" in g_fl2v["6"]["inputs"]["prompt"]

    # 3. h3-r2v (20-step non-turbo mode)
    g_r2v, _, _ = wf.build_h3_graph(
        mode="h3-r2v",
        prompt="@图片1 拿着茶杯用 @音频1 说话",
        ref_image_names=["char.png", "bg.png"],
        ref_audio_names=["voice.wav"],
        turbo=False,
    )
    assert "2" not in g_r2v
    assert g_r2v["1"]["inputs"]["unet_name"] == wf.MODEL_FILENAMES["ref2va"]
    assert g_r2v["8"]["inputs"]["steps"] == 20
    assert g_r2v["6"]["class_type"] == "MiniMaxH3ReferenceToVideo"
    assert g_r2v["6"]["inputs"]["ref_images.ref_image_0"] == ["30", 0]
    assert g_r2v["6"]["inputs"]["ref_audios.ref_audio_0"] == ["40", 0]

    # 4. h3-lipsync
    g_lip, _, _ = wf.build_h3_graph(
        mode="h3-lipsync",
        prompt="@图片1 对着镜头清晰说出台词",
        ref_image_names=["actor.png"],
        drive_audio_name="speech.wav",
    )
    assert g_lip["45"]["class_type"] == "LoadAudio"
    assert g_lip["16"]["class_type"] == "MiniMaxH3AddGuide"
    assert g_lip["7"]["inputs"]["conditioning"] == ["16", 0]


def test_subapps_history_lock_is_reentrant() -> None:
    """Guard against recursive HISTORY_LOCK deadlock in sub-app servers."""
    root = Path(__file__).resolve().parent.parent
    for rel in ("apps/minimax_h3/server.py", "apps/qwen_image_21/server.py"):
        txt = (root / rel).read_text(encoding="utf-8")
        assert "HISTORY_LOCK = threading.RLock()" in txt, f"{rel} must use threading.RLock for HISTORY_LOCK"
        assert '@app.get("/api/jobs")' in txt, f"{rel} must expose GET /api/jobs for refresh progress recovery"
