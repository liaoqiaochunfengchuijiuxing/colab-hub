"""Dual-channel persistent networking: Tailscale (intranet) + Cloudflare Named Tunnel (HTTP/2)."""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .auth import TokenStore
from .config import HubConfig

TS_LOCAL_STATE_DIR = Path("/var/lib/tailscale")
TS_LOCAL_STATE = TS_LOCAL_STATE_DIR / "tailscaled.state"
TS_SOCK = "/var/run/tailscale/tailscaled.sock"
CF_LOCAL_DIR = Path("/root/.cloudflared")
INFO_JSON_PATH = Path("/tmp/tailscale_info.json")


@dataclass
class NetworkStatus:
    node_id: str
    ts_enabled: bool = False
    ts_connected: bool = False
    ts_hostname: str = ""
    ts_ip: str = ""
    ts_url: str = ""
    ts_auth_url: str = ""
    cf_enabled: bool = False
    cf_connected: bool = False
    cf_hostname: str = ""
    cf_tunnel_name: str = ""
    cf_tunnel_id: str = ""
    cf_url: str = ""
    cf_needs_login: bool = False
    cf_protocol: str = "http2"
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "ts_enabled": self.ts_enabled,
            "ts_connected": self.ts_connected,
            "ts_hostname": self.ts_hostname,
            "ts_ip": self.ts_ip,
            "ts_url": self.ts_url,
            "ts_auth_url": self.ts_auth_url,
            "cf_enabled": self.cf_enabled,
            "cf_connected": self.cf_connected,
            "cf_hostname": self.cf_hostname,
            "cf_tunnel_name": self.cf_tunnel_name,
            "cf_tunnel_id": self.cf_tunnel_id,
            "cf_url": self.cf_url,
            "cf_needs_login": self.cf_needs_login,
            "cf_protocol": self.cf_protocol,
            "errors": list(self.errors),
        }


def _run(cmd: list[str], timeout: float = 30.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _atomic_copy(src: Path, dst: Path) -> None:
    if not src.is_file() or src.stat().st_size == 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _is_linux() -> bool:
    return platform.system().lower() == "linux"


def _ensure_tailscale_installed() -> bool:
    if shutil.which("tailscale") and shutil.which("tailscaled"):
        return True
    if not _is_linux():
        return False
    res = subprocess.run(
        ["bash", "-lc", "curl -fsSL https://tailscale.com/install.sh | sh"],
        capture_output=True,
        text=True,
        timeout=180,
    )
    return res.returncode == 0 and bool(shutil.which("tailscale"))


def _ensure_cloudflared_installed() -> bool:
    if shutil.which("cloudflared"):
        return True
    if not _is_linux():
        return False
    arch = platform.machine().lower()
    dl_arch = "arm64" if ("arm" in arch or "aarch64" in arch) else "amd64"
    url = f"https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-{dl_arch}"
    res = subprocess.run(
        ["bash", "-lc", f"curl -fsSL {url} -o /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    return res.returncode == 0 and bool(shutil.which("cloudflared"))


def _start_tailscale(cfg: HubConfig, status: NetworkStatus, stop_event: threading.Event) -> None:
    status.ts_enabled = True
    status.ts_hostname = cfg.node.ts_hostname
    if not _ensure_tailscale_installed():
        status.errors.append("tailscale binary unavailable on this platform")
        return

    drive_state = cfg.network_state_dir / cfg.node.ts_state_name
    TS_LOCAL_STATE_DIR.mkdir(parents=True, exist_ok=True)
    Path("/var/run/tailscale").mkdir(parents=True, exist_ok=True)

    # Restore persisted state for this node if not already running
    if drive_state.is_file() and drive_state.stat().st_size > 0 and not TS_LOCAL_STATE.is_file():
        _atomic_copy(drive_state, TS_LOCAL_STATE)

    # Start tailscaled if socket not responding
    sock_ready = Path(TS_SOCK).exists()
    if not sock_ready:
        log_path = cfg.local_logs_dir / "tailscaled.log"
        log_f = open(log_path, "ab")
        subprocess.Popen(
            [
                "tailscaled",
                "--tun=userspace-networking",
                f"--state={TS_LOCAL_STATE}",
                f"--socket={TS_SOCK}",
                "--port=0",
            ],
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        for _ in range(30):
            if Path(TS_SOCK).exists():
                break
            time.sleep(0.5)

    # Check current status
    ts_cmd_base = ["tailscale", f"--socket={TS_SOCK}"]
    st = _run(ts_cmd_base + ["status", "--json"], timeout=15)
    backend_state = ""
    if st.returncode == 0:
        try:
            backend_state = json.loads(st.stdout).get("BackendState", "")
        except Exception:
            backend_state = ""

    if backend_state != "Running":
        up_cmd = ts_cmd_base + ["up", "--accept-dns=false", "--accept-routes=false"]
        # Preserve existing machine name from persisted state on primary node unless explicitly customized
        explicit_ts = bool(
            os.environ.get("COLAB_HUB_TS_HOSTNAME", "").strip()
            or (cfg.raw.get("network") or {}).get("ts_primary_hostname") not in ("", "colab-node", None)
        )
        if not (cfg.node.is_primary and drive_state.is_file() and not explicit_ts):
            up_cmd.append(f"--hostname={cfg.node.ts_hostname}")
        authkey = os.environ.get("TS_AUTHKEY", "").strip()
        authkey_file = cfg.network_state_dir / "ts_authkey.txt"
        if not authkey and authkey_file.is_file():
            try:
                authkey = authkey_file.read_text(encoding="utf-8").strip()
            except OSError:
                authkey = ""
        if authkey:
            up_cmd.append(f"--authkey={authkey}")

        try:
            up_res = _run(up_cmd, timeout=20)
            combined = (up_res.stdout or "") + "\n" + (up_res.stderr or "")
        except subprocess.TimeoutExpired as exc:
            combined = ((exc.stdout or "") if isinstance(exc.stdout, str) else "") + "\n" + (
                (exc.stderr or "") if isinstance(exc.stderr, str) else ""
            )

        m = re.search(r"https://login\.tailscale\.com/\S+", combined)
        if m:
            status.ts_auth_url = m.group(0)

    # Refresh IP and MagicDNS URL (poll briefly until tailscaled reports Running)
    for _ in range(10):
        st = _run(ts_cmd_base + ["status", "--json"], timeout=15)
        if st.returncode == 0:
            try:
                data = json.loads(st.stdout)
                if data.get("BackendState") == "Running":
                    self_node = data.get("Self") or {}
                    ips = self_node.get("TailscaleIPs") or []
                    dns_name = str(self_node.get("DNSName") or "").rstrip(".")
                    if self_node.get("HostName"):
                        status.ts_hostname = str(self_node["HostName"])
                    status.ts_ip = ips[0] if ips else ""
                    status.ts_connected = True

                    # Configure tailscale serve -> local Hub port
                    _run(ts_cmd_base + ["serve", "reset"], timeout=15)
                    serve_res = _run(ts_cmd_base + ["serve", "--bg", str(cfg.port)], timeout=15)
                    if serve_res.returncode == 0 and dns_name:
                        status.ts_url = f"https://{dns_name}"
                    elif status.ts_ip:
                        status.ts_url = f"http://{status.ts_ip}:{cfg.port}"

                    # Persist state immediately + background periodic sync
                    if cfg.network_state_dir.is_dir():
                        _atomic_copy(TS_LOCAL_STATE, drive_state)
                    break
            except Exception as exc:
                status.errors.append(f"tailscale status parse failed: {exc}")
                break
        time.sleep(0.6)

    def _sync_loop() -> None:
        while not stop_event.wait(60.0):
            try:
                if cfg.network_state_dir.is_dir() and TS_LOCAL_STATE.is_file():
                    _atomic_copy(TS_LOCAL_STATE, drive_state)
            except Exception:
                pass

    if cfg.network_state_dir.is_dir():
        t = threading.Thread(target=_sync_loop, name="ts-state-sync", daemon=True)
        t.start()


def _sync_dir(src: Path, dst: Path) -> None:
    if not src.is_dir():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.is_file() and not item.name.endswith(".tmp"):
            _atomic_copy(item, dst / item.name)


def _find_or_create_cf_tunnel(
    tunnel_name: str,
    hostname: str,
    cf_local_dir: Path,
    cf_drive_dir: Path,
) -> tuple[str, Path | None, str]:
    """Return (tunnel_id, creds_file, error_message)."""
    meta_path = cf_local_dir / f"meta_{tunnel_name}.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            tid = str(meta.get("tunnel_id") or "")
            creds = cf_local_dir / f"{tid}.json"
            if tid and creds.is_file():
                # Ensure DNS route points to current hostname
                _run(["cloudflared", "tunnel", "route", "dns", "--overwrite-dns", tid, hostname], timeout=30)
                return tid, creds, ""
        except Exception:
            pass

    # Check if tunnel already exists on Cloudflare account and we have credentials locally
    lst = _run(["cloudflared", "tunnel", "list", "--output", "json"], timeout=30)
    if lst.returncode == 0:
        try:
            for item in json.loads(lst.stdout or "[]"):
                if item.get("name") == tunnel_name and not item.get("deleted_at"):
                    tid = str(item.get("id") or "")
                    creds = cf_local_dir / f"{tid}.json"
                    if tid and creds.is_file():
                        _run(["cloudflared", "tunnel", "route", "dns", "--overwrite-dns", tid, hostname], timeout=30)
                        _write_cf_meta(meta_path, cf_drive_dir, tid, tunnel_name, hostname)
                        return tid, creds, ""
        except Exception:
            pass

    # Create a new Named Tunnel (works automatically for gpu2/gpu3 using shared cert.pem)
    create_res = _run(["cloudflared", "tunnel", "create", tunnel_name], timeout=45)
    combined = (create_res.stdout or "") + "\n" + (create_res.stderr or "")
    m = re.search(r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})", combined, re.I)
    if not m:
        return "", None, f"cloudflared tunnel create failed: {combined.strip()[:300]}"
    tid = m.group(1)
    creds = cf_local_dir / f"{tid}.json"
    if not creds.is_file():
        return "", None, f"created tunnel {tid} but credential JSON missing at {creds}"

    route_res = _run(["cloudflared", "tunnel", "route", "dns", "--overwrite-dns", tid, hostname], timeout=30)
    if route_res.returncode != 0:
        err = (route_res.stderr or route_res.stdout or "").strip()
        return tid, creds, f"tunnel created ({tid}) but DNS route failed: {err[:300]}"

    _write_cf_meta(meta_path, cf_drive_dir, tid, tunnel_name, hostname)
    if cf_drive_dir.parent.is_dir():
        _atomic_copy(creds, cf_drive_dir / creds.name)
    return tid, creds, ""


def _write_cf_meta(meta_path: Path, cf_drive_dir: Path, tid: str, tunnel_name: str, hostname: str) -> None:
    payload = json.dumps(
        {"tunnel_id": tid, "tunnel_name": tunnel_name, "hostname": hostname, "updated_ts": time.time()},
        ensure_ascii=False,
        indent=2,
    )
    meta_path.write_text(payload, encoding="utf-8")
    if cf_drive_dir.parent.is_dir():
        cf_drive_dir.mkdir(parents=True, exist_ok=True)
        _atomic_copy(meta_path, cf_drive_dir / meta_path.name)


def _start_cloudflare(cfg: HubConfig, status: NetworkStatus) -> None:
    status.cf_enabled = True
    status.cf_hostname = cfg.node.cf_hostname
    status.cf_tunnel_name = cfg.node.cf_tunnel_name
    status.cf_protocol = cfg.cf_protocol or "http2"

    if not cfg.node.cf_hostname:
        status.errors.append("cf_hostname is empty; set network.cf_base_domain in Drive hub.yaml or --cf-domain")
        return

    if not _ensure_cloudflared_installed():
        status.errors.append("cloudflared binary unavailable on this platform")
        return

    cf_drive_dir = cfg.network_state_dir / "cloudflared"
    CF_LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    if cf_drive_dir.is_dir():
        _sync_dir(cf_drive_dir, CF_LOCAL_DIR)

    cert_file = CF_LOCAL_DIR / "cert.pem"
    if not cert_file.is_file():
        status.cf_needs_login = True
        status.errors.append(
            "Cloudflare cert.pem not found. Authorize once via Tailscale UI (/api/cf-login-url) or `cloudflared tunnel login`."
        )
        return

    tid, creds, err = _find_or_create_cf_tunnel(
        tunnel_name=cfg.node.cf_tunnel_name,
        hostname=cfg.node.cf_hostname,
        cf_local_dir=CF_LOCAL_DIR,
        cf_drive_dir=cf_drive_dir,
    )
    if err and not creds:
        status.errors.append(err)
        return
    if err:
        status.errors.append(err)

    status.cf_tunnel_id = tid
    config_yml = CF_LOCAL_DIR / f"config_{cfg.node.cf_tunnel_name}.yml"
    config_text = (
        f"tunnel: {tid}\n"
        f"credentials-file: {creds}\n"
        f"protocol: {status.cf_protocol}\n"
        f"ingress:\n"
        f"  - hostname: {cfg.node.cf_hostname}\n"
        f"    service: http://127.0.0.1:{cfg.port}\n"
        f"  - service: http_status:404\n"
    )
    config_yml.write_text(config_text, encoding="utf-8")

    # Stop any stale cloudflared process targeting this tunnel name
    _run(["pkill", "-f", f"cloudflared.*{tid}"], timeout=10)
    time.sleep(0.5)

    log_path = cfg.local_logs_dir / f"cloudflared_{cfg.node.node_id}.log"
    log_f = open(log_path, "ab")
    subprocess.Popen(
        [
            "cloudflared",
            "tunnel",
            "--no-autoupdate",
            "--config",
            str(config_yml),
            "--protocol",
            status.cf_protocol,
            "run",
            tid,
        ],
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    # Wait briefly for connection registration in log
    connected = False
    for _ in range(24):
        time.sleep(0.5)
        try:
            tail = log_path.read_text(encoding="utf-8", errors="ignore")[-4000:]
            if "Registered tunnel connection" in tail:
                connected = True
                break
        except OSError:
            pass

    status.cf_connected = connected
    status.cf_url = f"https://{cfg.node.cf_hostname}"
    if not connected:
        status.errors.append("cloudflared launched; still waiting for edge registration (check cloudflared log)")


def start_cf_login_flow(cfg: HubConfig) -> dict[str, Any]:
    """Trigger `cloudflared tunnel login` in background and return the authorization URL."""
    if not _ensure_cloudflared_installed():
        return {"ok": False, "error": "cloudflared unavailable"}
    CF_LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    log_path = cfg.local_logs_dir / "cloudflared_login.log"
    if log_path.is_file():
        log_path.unlink(missing_ok=True)
    log_f = open(log_path, "wb")
    proc = subprocess.Popen(
        ["cloudflared", "tunnel", "login"],
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    # Watch for login URL and persist cert.pem to Drive once complete
    login_url = ""
    for _ in range(30):
        time.sleep(0.5)
        if log_path.is_file():
            txt = log_path.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"https://dash\.cloudflare\.com/\S+", txt)
            if m:
                login_url = m.group(0)
                break

    def _watch_cert() -> None:
        try:
            proc.wait(timeout=300)
            cert = CF_LOCAL_DIR / "cert.pem"
            if cert.is_file() and cfg.network_state_dir.is_dir():
                _atomic_copy(cert, cfg.network_state_dir / "cloudflared" / "cert.pem")
        except Exception:
            pass

    threading.Thread(target=_watch_cert, daemon=True).start()
    return {"ok": bool(login_url), "login_url": login_url, "log_path": str(log_path)}


def write_network_info_file(status: NetworkStatus, port: int) -> None:
    payload = {
        "node_id": status.node_id,
        "hostname": status.ts_hostname,
        "ip": status.ts_ip,
        "url": status.ts_url,
        "cf_hostname": status.cf_hostname,
        "cf_tunnel_name": status.cf_tunnel_name,
        "cf_url": status.cf_url,
        "port": port,
        "updated_ts": time.time(),
    }
    try:
        INFO_JSON_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


def start_network_channels(
    cfg: HubConfig,
    token_store: TokenStore,
    stop_event: threading.Event | None = None,
) -> NetworkStatus:
    """Ensure token exists and bring up enabled Tailscale + Cloudflare HTTP/2 channels."""
    # Ensure a persistent access token exists before exposing any tunnel
    _ = token_store.get_token()
    status = NetworkStatus(node_id=cfg.node.node_id)
    ev = stop_event or threading.Event()

    if cfg.enable_tailscale:
        try:
            _start_tailscale(cfg, status, ev)
        except Exception as exc:
            status.errors.append(f"tailscale error: {exc}")

    if cfg.enable_cloudflare:
        try:
            _start_cloudflare(cfg, status)
        except Exception as exc:
            status.errors.append(f"cloudflare error: {exc}")

    write_network_info_file(status, cfg.port)
    return status
