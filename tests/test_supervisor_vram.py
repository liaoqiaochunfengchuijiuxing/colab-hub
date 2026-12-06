"""Tests for AppSupervisor VRAM arbitration, LRU eviction, torch protection & process lifecycle."""

from __future__ import annotations

import subprocess
import sys
import textwrap
import time
from pathlib import Path

from colab_hub.catalog import BUILTIN_APPS, AppSpec
from colab_hub.config import load_hub_config
from colab_hub.supervisor import AppSupervisor, GpuInfo, _filter_requirements


def test_filter_requirements_preserves_colab_torch(tmp_path: Path) -> None:
    req = tmp_path / "requirements.txt"
    req.write_text(
        "# comment\ntorch>=2.5.0\ntorchvision==0.20.0\ntorchaudio\nfastapi>=0.115.0\nPillow>=10.0\n",
        encoding="utf-8",
    )
    filtered = _filter_requirements(req)
    assert filtered == ["fastapi>=0.115.0", "Pillow>=10.0"]


def test_vram_arbitration_evicts_lru_on_contention(tmp_path: Path) -> None:
    cfg = load_hub_config(
        drive_root=tmp_path / "drive" / "colab_hub",
        local_root=tmp_path / "local",
        network_state_dir=tmp_path / "drive" / "ts",
        instance_id="vram-vm",
    )

    # Simulate a 95 GB GPU (like Colab G4 RTX PRO 6000)
    gpu_state = {"used": 32.0, "total": 95.0}

    def fake_probe() -> GpuInfo:
        return GpuInfo(
            available=True,
            name="Sim-GPU-95G",
            vram_total_gb=gpu_state["total"],
            vram_used_gb=gpu_state["used"],
            vram_free_gb=gpu_state["total"] - gpu_state["used"],
        )

    class _FakeProc:
        def __init__(self, pid: int) -> None:
            self.pid = pid
            self.returncode = None

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = 0

        def kill(self):
            self.returncode = -9

        def wait(self, timeout=None):
            self.returncode = 0
            return 0

    sup = AppSupervisor(cfg, dict(BUILTIN_APPS), gpu_probe=fake_probe, skip_venv_setup=True)
    try:
        # Mark qwen-image-21 (32 GB) as running
        qwen = sup._apps["qwen-image-21"]
        qwen.proc = _FakeProc(1001)  # type: ignore[assignment]
        qwen.pid = 1001
        qwen.state = "running"
        qwen.last_active_ts = time.time() - 120

        # Starting minimax-h3 requires 60 GB + 6 GB reserve = 66 GB; free is 63 GB -> must evict qwen-image-21
        evict = sup.plan_vram_evictions("minimax-h3")
        assert evict == ["qwen-image-21"]

        # On a hypothetical 140 GB GPU, both fit together -> no eviction needed
        gpu_state["total"] = 140.0
        assert sup.plan_vram_evictions("minimax-h3") == []
    finally:
        sup.close()


def test_real_subprocess_start_health_and_stop(tmp_path: Path) -> None:
    app_dir = tmp_path / "dummy_app"
    app_dir.mkdir()
    (app_dir / "server.py").write_text(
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
                    self.wfile.write(json.dumps({"ok": True, "path": self.path, "prefix": self.headers.get("X-Forwarded-Prefix", "")}).encode())
            socketserver.TCPServer.allow_reuse_address = True
            with socketserver.TCPServer(("127.0.0.1", port), H) as s:
                s.serve_forever()
            """
        ),
        encoding="utf-8",
    )

    spec = AppSpec(
        slug="dummy-echo",
        name="Dummy Echo",
        description="test app",
        port=18991,
        vram_gb=1.0,
        app_dir=str(app_dir),
        entrypoint="server.py",
        venv_name="dummy",
    )
    cfg = load_hub_config(
        drive_root=tmp_path / "drive" / "colab_hub",
        local_root=tmp_path / "local",
        network_state_dir=tmp_path / "drive" / "ts",
        instance_id="proc-vm",
    )
    sup = AppSupervisor(cfg, {"dummy-echo": spec}, skip_venv_setup=True)
    try:
        res = sup.start_app("dummy-echo", wait_http_seconds=10.0)
        assert res["app"]["state"] == "running"
        assert res["app"]["health"]["ok"] is True

        stopped = sup.stop_app("dummy-echo")
        assert stopped["state"] == "stopped"
        assert stopped["pid"] is None
    finally:
        sup.close()
