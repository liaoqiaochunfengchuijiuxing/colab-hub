#!/usr/bin/env python3
"""One-line launcher for Colab Hub (single-GPU & automatic multi-GPU cluster orchestration)."""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

HUB_DEPS = [
    "fastapi>=0.115.0",
    "uvicorn[standard]>=0.30.0",
    "httpx>=0.27.0",
    "websockets>=13.0",
    "pyyaml>=6.0",
    "python-multipart>=0.0.12",
    "mcp>=1.9.0",
    "huggingface-hub>=0.28.0",
    "hf-transfer>=0.1.8",
    "pillow>=10.0.0",
]


def _ensure_hub_dependencies(skip_install: bool) -> None:
    if skip_install:
        return
    missing = []
    checks = {
        "fastapi": "fastapi",
        "uvicorn": "uvicorn",
        "httpx": "httpx",
        "websockets": "websockets",
        "yaml": "pyyaml",
        "mcp": "mcp",
        "huggingface_hub": "huggingface-hub",
        "hf_transfer": "hf-transfer",
        "PIL": "pillow",
    }
    for mod, pkg in checks.items():
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)

    try:
        import importlib.metadata

        importlib.metadata.version("python-multipart")
    except Exception:
        missing.append("python-multipart")

    if not missing:
        return

    print(f"[colab-hub] Installing lightweight gateway deps: {', '.join(missing)}", flush=True)
    if shutil.which("uv"):
        subprocess.run(["uv", "pip", "install", "--system", "-q", *HUB_DEPS], check=True)
    else:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *HUB_DEPS], check=True)


def _stop_previous_hub(port: int) -> None:
    if platform.system().lower() == "windows":
        return
    subprocess.run(["pkill", "-f", "colab_hub\\.server"], capture_output=True)
    time.sleep(0.6)


def _wait_ping(port: int, timeout_sec: float = 30.0) -> bool:
    deadline = time.time() + timeout_sec
    url = f"http://127.0.0.1:{port}/api/ping"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch Colab Hub console, concurrent downloader & MCP gateway.")
    parser.add_argument("--port", type=int, default=None, help="Hub HTTP port (default 7860)")
    parser.add_argument("--node", default="auto", help="Node ID: auto (main -> gpu2 -> gpu3) or explicit name")
    parser.add_argument("--drive-root", default=None, help="Google Drive root for colab_hub data")
    parser.add_argument("--net-state-dir", default=None, help="Google Drive dir for tailscale/cloudflared state")
    parser.add_argument("--local-root", default=None, help="Local NVMe runtime cache dir")
    parser.add_argument("--cf-domain", default=None, help="Override Cloudflare hostname for this node")
    parser.add_argument("--ts-hostname", default=None, help="Override Tailscale hostname for this node")
    parser.add_argument("--autostart", default=None, help="Comma-separated apps to auto-start (default: none)")
    parser.add_argument("--no-prefetch", action="store_true", help="Do not pre-download default model packages on boot")
    parser.add_argument("--no-ts", action="store_true", help="Disable Tailscale channel")
    parser.add_argument("--no-cf", action="store_true", help="Disable Cloudflare Named Tunnel channel")
    parser.add_argument("--skip-install", action="store_true", help="Skip installing Python dependencies")
    parser.add_argument("--foreground", action="store_true", help="Run Hub server in foreground instead of daemonizing")
    args = parser.parse_args()

    _ensure_hub_dependencies(args.skip_install)

    from colab_hub.auth import TokenStore
    from colab_hub.config import load_hub_config
    from colab_hub.network import start_network_channels
    from colab_hub.supervisor import probe_gpu_nvidia_smi

    autostart_list = None
    if args.autostart is not None:
        autostart_list = [s.strip() for s in args.autostart.split(",") if s.strip()]

    cfg = load_hub_config(
        drive_root=args.drive_root,
        local_root=args.local_root,
        network_state_dir=args.net_state_dir,
        port=args.port,
        node_id=args.node,
        cf_domain=args.cf_domain,
        ts_hostname=args.ts_hostname,
        enable_tailscale=False if args.no_ts else None,
        enable_cloudflare=False if args.no_cf else None,
        autostart=autostart_list,
    )
    cfg.ensure_dirs()

    if not cfg.drive_available:
        print(
            "[colab-hub] ⚠️ Google Drive 未挂载（仅使用本地临时存储）。"
            "在 Colab 中建议先执行: from google.colab import drive; drive.mount('/content/drive')",
            flush=True,
        )

    token_store = TokenStore(cfg.network_state_dir / "access_token.txt")
    net_status = start_network_channels(cfg, token_store)

    # Propagate resolved node identity & config to the Hub server process
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["COLAB_HUB_PORT"] = str(cfg.port)
    env["COLAB_HUB_NODE_ID"] = cfg.node.node_id
    env["COLAB_HUB_INSTANCE_ID"] = cfg.node.instance_id
    env["COLAB_HUB_DRIVE_ROOT"] = str(cfg.drive_root)
    env["COLAB_HUB_LOCAL_ROOT"] = str(cfg.local_root)
    env["COLAB_HUB_NET_STATE_DIR"] = str(cfg.network_state_dir)
    if cfg.node.cf_hostname:
        env["COLAB_HUB_CF_DOMAIN"] = cfg.node.cf_hostname
    if cfg.node.ts_hostname:
        env["COLAB_HUB_TS_HOSTNAME"] = cfg.node.ts_hostname
    if args.no_prefetch:
        env["COLAB_HUB_NO_PREFETCH"] = "1"
    if autostart_list is not None:
        env["COLAB_HUB_AUTOSTART"] = ",".join(autostart_list)

    _stop_previous_hub(cfg.port)

    if args.foreground:
        os.execvpe(sys.executable, [sys.executable, "-m", "colab_hub.server"], env)
        return 0

    log_path = cfg.local_logs_dir / "hub_server.log"
    log_f = open(log_path, "ab")
    popen_kw: dict = {"cwd": str(REPO_ROOT), "env": env, "stdout": log_f, "stderr": subprocess.STDOUT}
    if platform.system().lower() != "windows":
        popen_kw["start_new_session"] = True
    proc = subprocess.Popen([sys.executable, "-m", "colab_hub.server"], **popen_kw)

    ready = _wait_ping(cfg.port, timeout_sec=35.0)
    gpu = probe_gpu_nvidia_smi()

    print("\n" + "=" * 68, flush=True)
    print(f"⚡ Colab Hub 启动{'成功' if ready else '中（请检查日志）'}  |  PID={proc.pid}", flush=True)
    print(f"   节点身份 : {cfg.node.node_id} ({'主节点' if cfg.node.is_primary else '多卡扩展节点'})", flush=True)
    print(f"   GPU 硬件 : {gpu.name} ({gpu.vram_used_gb:.1f}/{gpu.vram_total_gb:.1f} GB)" if gpu.available else "   GPU 硬件 : CPU 模式", flush=True)
    print(f"   云盘目录 : {cfg.drive_root} ({'已挂载' if cfg.drive_available else '未挂载'})", flush=True)
    print(f"   默认预下 : {cfg.default_packages if not args.no_prefetch else '已跳过 (--no-prefetch)'}", flush=True)
    print("-" * 68, flush=True)
    if net_status.cf_url:
        print(f"   🌐 Web 控制台 : {net_status.cf_url}/", flush=True)
        print(f"   🔌 MCP 入口   : {net_status.cf_url}/mcp  (Authorization: Bearer <access_token>)", flush=True)
    if net_status.ts_url:
        print(f"   🔒 Tailscale  : {net_status.ts_url}/  (内网免密直连)", flush=True)
    elif net_status.ts_auth_url:
        print(f"   🔑 Tailscale 首次授权链接: {net_status.ts_auth_url}", flush=True)
    print(f"   🏠 本地监听   : http://127.0.0.1:{cfg.port}/", flush=True)
    print(f"   🔐 访问密码   : 存放于 Google Drive -> {cfg.network_state_dir / 'access_token.txt'}", flush=True)
    if net_status.errors:
        print("   ⚠️ 网络提示   : " + " | ".join(net_status.errors), flush=True)
    print(f"   📜 服务日志   : {log_path}", flush=True)
    print("=" * 68 + "\n", flush=True)
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
