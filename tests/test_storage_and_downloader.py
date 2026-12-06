"""Tests for two-tier Drive AssetStore (multi-GPU shards) and concurrent Range DownloadManager."""

from __future__ import annotations

import hashlib
import http.server
import socketserver
import threading
import time
from pathlib import Path

from colab_hub.catalog import BUILTIN_PACKAGES, ModelFileSpec, ModelPackageSpec
from colab_hub.config import load_hub_config
from colab_hub.downloader import DownloadManager, download_file_range_concurrent
from colab_hub.storage import AssetStore


class _RangeRequestHandler(http.server.BaseHTTPRequestHandler):
    payload: bytes = b""

    def log_message(self, format: str, *args) -> None:
        return

    def do_HEAD(self) -> None:
        self.send_response(200)
        self.send_header("Content-Length", str(len(self.payload)))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()

    def do_GET(self) -> None:
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            s_str, e_str = rng[6:].split("-", 1)
            start = int(s_str)
            end = int(e_str) if e_str else len(self.payload) - 1
            chunk = self.payload[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(self.payload)}")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)
        else:
            self.send_response(200)
            self.send_header("Content-Length", str(len(self.payload)))
            self.end_headers()
            self.wfile.write(self.payload)


def test_cross_gpu_asset_shards_and_drive_fallback(tmp_path: Path) -> None:
    drive_root = tmp_path / "drive" / "colab_hub"
    (tmp_path / "drive").mkdir()

    cfg_main = load_hub_config(
        drive_root=drive_root,
        local_root=tmp_path / "local_main",
        network_state_dir=tmp_path / "drive" / "ts",
        node_id="main",
        instance_id="vm-main",
    )
    cfg_gpu2 = load_hub_config(
        drive_root=drive_root,
        local_root=tmp_path / "local_gpu2",
        network_state_dir=tmp_path / "drive" / "ts",
        node_id="gpu2",
        instance_id="vm-gpu2",
    )

    store_main = AssetStore(cfg_main)
    store_gpu2 = AssetStore(cfg_gpu2)
    try:
        # Node 1 writes a PNG and syncs to Drive
        local_png = cfg_main.local_work_dir / "outputs" / "sample.png"
        local_png.parent.mkdir(parents=True, exist_ok=True)
        raw_bytes = b"\x89PNG\r\n\x1a\n" + b"LOSSLESS_DATA" * 100
        local_png.write_bytes(raw_bytes)

        rec = store_main.register_asset(
            app_slug="qwen-image-21",
            local_path=local_png,
            prompt="neon cyberpunk alley",
            width=1024,
            height=1024,
            sync_now=True,
        )
        assert rec["synced_to_drive"] is True
        assert (cfg_main.drive_meta_dir / "assets_main.jsonl").is_file()

        # Node 2 refreshes from Drive shards and sees Node 1's asset even though it doesn't exist on Node 2's NVMe
        ingested = store_gpu2.refresh_from_drive()
        assert ingested == 1
        listed = store_gpu2.list_assets(app_slug="qwen-image-21")
        assert listed["total"] == 1
        assert listed["items"][0]["node_id"] == "main"

        resolved_path, _ = store_gpu2.resolve_asset_file(rec["id"])
        assert resolved_path is not None
        assert resolved_path.read_bytes() == raw_bytes

        # Node 2 writes its own heartbeat; Node 1 sees both nodes in cluster view
        store_main.write_heartbeat({"gpu_name": "RTX PRO 6000", "vram_used_gb": 30.0, "vram_total_gb": 95.0})
        store_gpu2.write_heartbeat({"gpu_name": "A100 80GB", "vram_used_gb": 12.0, "vram_total_gb": 80.0})
        cluster = store_main.list_cluster_nodes()
        assert {n["node_id"] for n in cluster} == {"main", "gpu2"}

        # Deleting on Node 1 propagates tombstone to Node 2
        assert store_main.delete_asset(rec["id"]) is True
        store_gpu2.refresh_from_drive()
        assert store_gpu2.list_assets()["total"] == 0
    finally:
        store_main.close()
        store_gpu2.close()


def test_concurrent_range_downloader_and_preferences(tmp_path: Path) -> None:
    # 18 MB payload (>16 MB threshold) to exercise multi-connection Range path + pwrite/lseek
    payload = (b"0123456789ABCDEF" * 65536) * 18  # 18 MiB exact
    expected_sha = hashlib.sha256(payload).hexdigest()

    class _Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True

    _RangeRequestHandler.payload = payload
    srv = _Server(("127.0.0.1", 0), _RangeRequestHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    try:
        dest = tmp_path / "dl" / "weights.bin"
        bytes_seen = []
        download_file_range_concurrent(
            url=f"http://127.0.0.1:{port}/weights.bin",
            dest=dest,
            expected_size=len(payload),
            connections=8,
            chunk_size_mb=4,
            on_bytes=bytes_seen.append,
        )
        assert dest.is_file()
        assert dest.stat().st_size == len(payload)
        assert hashlib.sha256(dest.read_bytes()).hexdigest() == expected_sha
        assert sum(bytes_seen) == len(payload)

        # DownloadManager default packages & Drive custom model pull
        drive_root = tmp_path / "drive" / "colab_hub"
        (tmp_path / "drive").mkdir()
        cfg = load_hub_config(
            drive_root=drive_root,
            local_root=tmp_path / "local_rt",
            network_state_dir=tmp_path / "drive" / "ts",
            instance_id="dl-vm",
        )
        pkgs = dict(BUILTIN_PACKAGES)
        pkgs["test-url-pkg"] = ModelPackageSpec(
            id="test-url-pkg",
            name="Test URL Package",
            description="local range test",
            kind="url",
            approx_gb=0.02,
            app_slug="custom",
            url=f"http://127.0.0.1:{port}/weights.bin",
            target_subdir="test_url",
        )
        dm = DownloadManager(cfg, pkgs)
        try:
            assert dm.get_default_packages() == ["qwen-image-21"]
            updated = dm.set_default_packages(["qwen-image-21", "h3-common", "nonexistent"])
            assert updated == ["qwen-image-21", "h3-common"]

            # Test private model staging from Drive
            priv = cfg.drive_models_dir / "my_lora.safetensors"
            priv.parent.mkdir(parents=True, exist_ok=True)
            priv.write_bytes(b"PRIVATE_LORA_WEIGHTS")
            j = dm.start_custom_download(kind="drive", source="my_lora.safetensors", target_subdir="loras")
            for _ in range(40):
                cur = dm.get_job(j["job_id"])
                if cur and cur["status"] in ("completed", "failed"):
                    break
                time.sleep(0.1)
            cur = dm.get_job(j["job_id"])
            assert cur and cur["status"] == "completed"
            assert (cfg.local_models_dir / "loras" / "my_lora.safetensors").read_bytes() == b"PRIVATE_LORA_WEIGHTS"
        finally:
            dm.shutdown()
    finally:
        srv.shutdown()
        srv.server_close()
