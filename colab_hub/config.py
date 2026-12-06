"""Layered configuration loader and multi-GPU automatic node allocator."""

from __future__ import annotations

import copy
import json
import os
import re
import socket
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "config.example.yaml"
HEARTBEAT_TTL_SECONDS = 90.0


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        elif v is not None:
            merged[k] = copy.deepcopy(v)
    return merged


def _sanitize_node_id(raw: str) -> str:
    clean = re.sub(r"[^a-z0-9-]+", "-", raw.strip().lower()).strip("-")
    return clean or "main"


@dataclass
class ResolvedNodeIdentity:
    node_id: str
    instance_id: str
    ts_hostname: str
    ts_state_name: str
    cf_hostname: str
    cf_tunnel_name: str
    is_primary: bool


@dataclass
class HubConfig:
    repo_root: Path
    port: int
    drive_root: Path
    network_state_dir: Path
    local_root: Path
    vram_reserve_gb: float
    node: ResolvedNodeIdentity

    enable_tailscale: bool
    enable_cloudflare: bool
    cf_base_domain: str
    cf_subdomain_prefix: str
    cf_protocol: str

    default_packages: list[str]
    max_concurrent_jobs: int
    range_connections: int
    chunk_size_mb: int
    prefer_ram_tmpfs: bool

    autostart_apps: list[str]
    default_idle_unload_minutes: int

    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def drive_available(self) -> bool:
        # Consider Drive mounted if drive_root exists or its parent exists (e.g. /content/drive/MyDrive)
        return self.drive_root.exists() or self.drive_root.parent.exists()

    @property
    def drive_config_dir(self) -> Path:
        return self.drive_root / "config"

    @property
    def drive_config_file(self) -> Path:
        return self.drive_config_dir / "hub.yaml"

    @property
    def drive_outputs_dir(self) -> Path:
        return self.drive_root / "outputs"

    @property
    def drive_models_dir(self) -> Path:
        return self.drive_root / "models"

    @property
    def drive_meta_dir(self) -> Path:
        return self.drive_root / "meta"

    @property
    def drive_nodes_dir(self) -> Path:
        return self.drive_meta_dir / "nodes"

    @property
    def local_venvs_dir(self) -> Path:
        return self.local_root / "venvs"

    @property
    def local_hf_cache_dir(self) -> Path:
        return self.local_root / "hf_cache"

    @property
    def local_models_dir(self) -> Path:
        return self.local_root / "models"

    @property
    def local_work_dir(self) -> Path:
        return self.local_root / "work"

    @property
    def local_logs_dir(self) -> Path:
        return self.local_root / "logs"

    def ensure_dirs(self) -> None:
        for p in (
            self.local_root,
            self.local_venvs_dir,
            self.local_hf_cache_dir,
            self.local_models_dir,
            self.local_work_dir,
            self.local_work_dir / "outputs",
            self.local_logs_dir,
        ):
            p.mkdir(parents=True, exist_ok=True)
        if self.drive_available:
            for p in (
                self.drive_root,
                self.drive_config_dir,
                self.drive_outputs_dir,
                self.drive_models_dir,
                self.drive_meta_dir,
                self.drive_nodes_dir,
                self.network_state_dir,
            ):
                p.mkdir(parents=True, exist_ok=True)


def discover_existing_network_defaults(network_state_dir: Path) -> dict[str, str]:
    """Auto-discover existing Cloudflare/Tailscale names from persisted Drive state (zero hardcoding)."""
    found: dict[str, str] = {}
    cf_dir = network_state_dir / "cloudflared"
    if cf_dir.is_dir():
        metas = sorted(cf_dir.glob("meta_*.json"))
        for meta_path in metas:
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                hostname = str(data.get("hostname") or "").strip()
                tname = str(data.get("tunnel_name") or "").strip()
                if hostname and "." in hostname:
                    found.setdefault("cf_primary_hostname", hostname)
                    parts = hostname.split(".")
                    if len(parts) >= 3:
                        found.setdefault("cf_base_domain", ".".join(parts[1:]))
                        found.setdefault("cf_subdomain_prefix", re.sub(r"\d+$", "", parts[0]) or "colab")
                if tname:
                    found.setdefault("cf_primary_tunnel_name", tname)
            except Exception:
                continue

    # Also check /tmp/tailscale_info.json if already launched in current runtime
    ts_info = Path("/tmp/tailscale_info.json")
    if ts_info.is_file():
        try:
            info = json.loads(ts_info.read_text(encoding="utf-8"))
            if info.get("hostname"):
                found.setdefault("ts_primary_hostname", str(info["hostname"]))
            if info.get("cf_hostname"):
                found.setdefault("cf_primary_hostname", str(info["cf_hostname"]))
                parts = str(info["cf_hostname"]).split(".")
                if len(parts) >= 3:
                    found.setdefault("cf_base_domain", ".".join(parts[1:]))
            if info.get("cf_tunnel_name"):
                found.setdefault("cf_primary_tunnel_name", str(info["cf_tunnel_name"]))
        except Exception:
            pass
    return found


def list_live_nodes(drive_nodes_dir: Path, now: float | None = None, ttl: float = HEARTBEAT_TTL_SECONDS) -> dict[str, dict[str, Any]]:
    """Return currently active nodes from Drive heartbeat files."""
    ts_now = time.time() if now is None else now
    live: dict[str, dict[str, Any]] = {}
    if not drive_nodes_dir.is_dir():
        return live
    for fpath in drive_nodes_dir.glob("*.json"):
        try:
            data = json.loads(fpath.read_text(encoding="utf-8"))
            updated = float(data.get("updated_ts", 0))
            if ts_now - updated <= ttl:
                nid = str(data.get("node_id") or fpath.stem)
                live[nid] = data
        except Exception:
            continue
    return live


def allocate_node_id(
    requested: str,
    drive_nodes_dir: Path,
    instance_id: str,
    now: float | None = None,
) -> str:
    """Resolve node_id. When 'auto', claim 'main' if free, otherwise 'gpu2', 'gpu3', ... without collisions."""
    req = (requested or "auto").strip().lower()
    if req and req != "auto":
        return _sanitize_node_id(req)

    live = list_live_nodes(drive_nodes_dir, now=now)
    # Reuse our own node_id if this same instance is restarting
    for nid, info in live.items():
        if info.get("instance_id") == instance_id:
            return nid

    if "main" not in live:
        return "main"

    idx = 2
    while f"gpu{idx}" in live:
        idx += 1
    return f"gpu{idx}"


def resolve_node_identity(
    node_id: str,
    instance_id: str,
    net_cfg: dict[str, Any],
    discovered: dict[str, str],
    cf_domain_override: str = "",
    ts_hostname_override: str = "",
) -> ResolvedNodeIdentity:
    """Derive non-colliding Tailscale and Cloudflare identities for single or multi-GPU deployments."""
    is_primary = node_id == "main"

    ts_primary = (
        ts_hostname_override
        or str(net_cfg.get("ts_primary_hostname") or "").strip()
        or discovered.get("ts_primary_hostname")
        or "colab-node"
    )
    ts_prefix = str(net_cfg.get("ts_hostname_prefix") or "colab").strip() or "colab"
    ts_primary_state = str(net_cfg.get("ts_primary_state_name") or "tailscaled.state").strip()

    cf_base = (
        str(net_cfg.get("cf_base_domain") or "").strip()
        or discovered.get("cf_base_domain")
        or ""
    )
    cf_prefix = (
        str(net_cfg.get("cf_subdomain_prefix") or "").strip()
        or discovered.get("cf_subdomain_prefix")
        or "colab"
    )
    cf_primary_host = (
        cf_domain_override
        or str(net_cfg.get("cf_primary_hostname") or "").strip()
        or discovered.get("cf_primary_hostname")
        or (f"{cf_prefix}.{cf_base}" if cf_base else "")
    )
    cf_primary_tunnel = (
        str(net_cfg.get("cf_primary_tunnel_name") or "").strip()
        or discovered.get("cf_primary_tunnel_name")
        or "colab-main"
    )

    if is_primary:
        ts_hostname = ts_hostname_override or ts_primary
        ts_state_name = ts_primary_state
        cf_hostname = cf_domain_override or cf_primary_host
        cf_tunnel_name = cf_primary_tunnel
    else:
        # Derive clean secondary suffix: gpu2 -> "2", custom-node -> "-custom-node"
        m = re.match(r"^gpu(\d+)$", node_id)
        num_suffix = m.group(1) if m else f"-{node_id}"
        ts_hostname = ts_hostname_override or f"{ts_prefix}-{node_id}"
        ts_state_name = f"tailscaled-{node_id}.state"
        if cf_domain_override:
            cf_hostname = cf_domain_override
        elif cf_base:
            cf_hostname = f"{cf_prefix}{num_suffix}.{cf_base}"
        else:
            cf_hostname = ""
        cf_tunnel_name = f"{cf_prefix}-{node_id}"

    return ResolvedNodeIdentity(
        node_id=node_id,
        instance_id=instance_id,
        ts_hostname=ts_hostname,
        ts_state_name=ts_state_name,
        cf_hostname=cf_hostname,
        cf_tunnel_name=cf_tunnel_name,
        is_primary=is_primary,
    )


def load_hub_config(
    *,
    drive_root: str | Path | None = None,
    local_root: str | Path | None = None,
    network_state_dir: str | Path | None = None,
    port: int | None = None,
    node_id: str | None = None,
    cf_domain: str | None = None,
    ts_hostname: str | None = None,
    enable_tailscale: bool | None = None,
    enable_cloudflare: bool | None = None,
    autostart: list[str] | None = None,
    instance_id: str | None = None,
) -> HubConfig:
    """Load merged HubConfig: repo example -> Drive hub.yaml -> env -> explicit overrides."""
    base_raw: dict[str, Any] = {}
    if DEFAULT_CONFIG_PATH.is_file():
        base_raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")) or {}

    eff_drive_root = Path(
        drive_root
        or os.environ.get("COLAB_HUB_DRIVE_ROOT")
        or base_raw.get("hub", {}).get("drive_root", "/content/drive/MyDrive/colab_hub")
    )
    drive_cfg_file = eff_drive_root / "config" / "hub.yaml"
    drive_raw: dict[str, Any] = {}
    if drive_cfg_file.is_file():
        try:
            drive_raw = yaml.safe_load(drive_cfg_file.read_text(encoding="utf-8")) or {}
        except Exception:
            drive_raw = {}

    merged = _deep_merge(base_raw, drive_raw)
    hub_sec = merged.setdefault("hub", {})
    net_sec = merged.setdefault("network", {})
    dl_sec = merged.setdefault("downloads", {})
    apps_sec = merged.setdefault("apps", {})

    eff_local_root = Path(
        local_root
        or os.environ.get("COLAB_HUB_LOCAL_ROOT")
        or hub_sec.get("local_root", "/content/hub_runtime")
    )
    eff_net_dir = Path(
        network_state_dir
        or os.environ.get("COLAB_HUB_NET_STATE_DIR")
        or hub_sec.get("network_state_dir", "/content/drive/MyDrive/tailscale_colab")
    )
    eff_port = int(port or os.environ.get("COLAB_HUB_PORT") or hub_sec.get("port", 7860))

    # Stable per-VM instance id (survives hub process restarts on the same Colab VM)
    inst_file = eff_local_root / ".instance_id"
    if instance_id:
        eff_inst_id = instance_id
    elif os.environ.get("COLAB_HUB_INSTANCE_ID"):
        eff_inst_id = os.environ["COLAB_HUB_INSTANCE_ID"]
    elif inst_file.is_file():
        eff_inst_id = inst_file.read_text(encoding="utf-8").strip()
    else:
        eff_inst_id = f"{socket.gethostname()}-{uuid.uuid4().hex[:8]}"
        try:
            eff_local_root.mkdir(parents=True, exist_ok=True)
            inst_file.write_text(eff_inst_id, encoding="utf-8")
        except OSError:
            pass

    req_node = (
        node_id
        or os.environ.get("COLAB_HUB_NODE_ID")
        or str(hub_sec.get("node_id", "auto"))
    )
    eff_node_id = allocate_node_id(req_node, eff_drive_root / "meta" / "nodes", eff_inst_id)

    discovered = discover_existing_network_defaults(eff_net_dir)
    eff_cf_domain = cf_domain or os.environ.get("COLAB_HUB_CF_DOMAIN", "")
    eff_ts_host = ts_hostname or os.environ.get("COLAB_HUB_TS_HOSTNAME", "")

    node_ident = resolve_node_identity(
        node_id=eff_node_id,
        instance_id=eff_inst_id,
        net_cfg=net_sec,
        discovered=discovered,
        cf_domain_override=eff_cf_domain,
        ts_hostname_override=eff_ts_host,
    )

    eff_enable_ts = (
        enable_tailscale
        if enable_tailscale is not None
        else bool(net_sec.get("enable_tailscale", True))
    )
    eff_enable_cf = (
        enable_cloudflare
        if enable_cloudflare is not None
        else bool(net_sec.get("enable_cloudflare", True))
    )

    env_autostart = os.environ.get("COLAB_HUB_AUTOSTART", "").strip()
    if autostart is not None:
        eff_autostart = list(autostart)
    elif env_autostart:
        eff_autostart = [s.strip() for s in env_autostart.split(",") if s.strip()]
    else:
        eff_autostart = list(apps_sec.get("autostart") or [])

    default_pkgs = list(dl_sec.get("default_packages") or ["qwen-image-21"])
    env_prefetch = os.environ.get("COLAB_HUB_DEFAULT_PACKAGES", "").strip()
    if env_prefetch:
        default_pkgs = [s.strip() for s in env_prefetch.split(",") if s.strip()]

    return HubConfig(
        repo_root=REPO_ROOT,
        port=eff_port,
        drive_root=eff_drive_root,
        network_state_dir=eff_net_dir,
        local_root=eff_local_root,
        vram_reserve_gb=float(hub_sec.get("vram_reserve_gb", 6.0)),
        node=node_ident,
        enable_tailscale=eff_enable_ts,
        enable_cloudflare=eff_enable_cf,
        cf_base_domain=str(net_sec.get("cf_base_domain") or discovered.get("cf_base_domain") or ""),
        cf_subdomain_prefix=str(net_sec.get("cf_subdomain_prefix") or discovered.get("cf_subdomain_prefix") or "colab"),
        cf_protocol=str(net_sec.get("cf_protocol") or "http2"),
        default_packages=default_pkgs,
        max_concurrent_jobs=max(1, int(dl_sec.get("max_concurrent_jobs", 3))),
        range_connections=max(4, int(dl_sec.get("range_connections", 32))),
        chunk_size_mb=max(8, int(dl_sec.get("chunk_size_mb", 64))),
        prefer_ram_tmpfs=bool(dl_sec.get("prefer_ram_tmpfs", False)),
        autostart_apps=eff_autostart,
        default_idle_unload_minutes=int(apps_sec.get("default_idle_unload_minutes", 45)),
        raw=merged,
    )


def save_user_preferences(cfg: HubConfig, patch: dict[str, Any]) -> dict[str, Any]:
    """Persist user-editable settings (e.g. default_packages, autostart) to Drive config/hub.yaml."""
    existing: dict[str, Any] = {}
    target = cfg.drive_config_file if cfg.drive_available else (cfg.local_root / "hub.yaml")
    if target.is_file():
        try:
            existing = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
        except Exception:
            existing = {}

    updated = _deep_merge(existing, patch)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".yaml.tmp")
    tmp.write_text(yaml.safe_dump(updated, allow_unicode=True, sort_keys=False), encoding="utf-8")
    os.replace(tmp, target)
    return updated
