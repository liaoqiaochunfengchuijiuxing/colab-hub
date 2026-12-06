"""On-demand App Supervisor with isolated uv venvs, GPU telemetry, VRAM arbitration & idle auto-unload."""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import signal
import subprocess
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .catalog import AppSpec
from .config import HubConfig


@dataclass
class GpuInfo:
    available: bool = False
    name: str = "CPU / No GPU"
    vram_total_gb: float = 0.0
    vram_used_gb: float = 0.0
    vram_free_gb: float = 0.0
    utilization_pct: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "name": self.name,
            "vram_total_gb": round(self.vram_total_gb, 2),
            "vram_used_gb": round(self.vram_used_gb, 2),
            "vram_free_gb": round(self.vram_free_gb, 2),
            "utilization_pct": self.utilization_pct,
        }


def probe_gpu_nvidia_smi() -> GpuInfo:
    """Query GPU state via nvidia-smi without allocating a CUDA context in the Hub process."""
    if not shutil.which("nvidia-smi"):
        return GpuInfo()
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return GpuInfo()
        line = res.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        name = parts[0]
        total_mib = float(parts[1])
        used_mib = float(parts[2])
        util = int(float(parts[3])) if len(parts) > 3 and parts[3].replace(".", "", 1).isdigit() else 0
        total_gb = total_mib / 1024.0
        used_gb = used_mib / 1024.0
        return GpuInfo(
            available=True,
            name=name,
            vram_total_gb=total_gb,
            vram_used_gb=used_gb,
            vram_free_gb=max(0.0, total_gb - used_gb),
            utilization_pct=util,
        )
    except Exception:
        return GpuInfo()


@dataclass
class ManagedApp:
    spec: AppSpec
    log_path: Path
    state: str = "stopped"  # stopped | installing | starting | running | stopping | error
    pid: int | None = None
    proc: subprocess.Popen | None = field(default=None, repr=False)
    started_ts: float = 0.0
    last_active_ts: float = 0.0
    last_error: str = ""
    health_detail: dict[str, Any] = field(default_factory=dict)

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def to_dict(self) -> dict[str, Any]:
        alive = self.is_alive()
        eff_state = self.state
        if eff_state in ("running", "starting") and not alive and self.proc is not None:
            eff_state = "error" if (self.proc.returncode or 0) != 0 else "stopped"
        now = time.time()
        idle_sec = round(max(0.0, now - self.last_active_ts), 1) if (alive and self.last_active_ts > 0) else 0.0
        uptime_sec = round(max(0.0, now - self.started_ts), 1) if (alive and self.started_ts > 0) else 0.0
        return {
            **self.spec.to_dict(),
            "state": eff_state,
            "pid": self.pid if alive else None,
            "started_ts": self.started_ts,
            "last_active_ts": self.last_active_ts,
            "uptime_sec": uptime_sec,
            "idle_sec": idle_sec,
            "last_error": self.last_error,
            "health": self.health_detail,
            "url_path": f"/app/{self.spec.slug}/",
        }


def _filter_requirements(req_path: Path) -> list[str]:
    """Read requirements.txt while protecting Colab's preinstalled CUDA torch/torchvision stack."""
    blocked_prefixes = ("torch", "torchvision", "torchaudio", "xformers")
    pkgs: list[str] = []
    for raw in req_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        low = line.lower()
        name_part = low.split("==")[0].split(">=")[0].split("<=")[0].split("~=")[0].split("[")[0].strip()
        if name_part in blocked_prefixes:
            continue
        pkgs.append(line)
    return pkgs


class AppSupervisor:
    """Manages on-demand sub-apps, isolated venvs, VRAM arbitration, health probes, and idle unload."""

    def __init__(
        self,
        cfg: HubConfig,
        apps: dict[str, AppSpec],
        *,
        gpu_probe: Callable[[], GpuInfo] = probe_gpu_nvidia_smi,
        spawn_fn: Callable[[AppSpec, Path, dict[str, str], Path], subprocess.Popen] | None = None,
        skip_venv_setup: bool = False,
    ) -> None:
        self.cfg = cfg
        self.cfg.ensure_dirs()
        self.gpu_probe = gpu_probe
        self._spawn_fn = spawn_fn
        self._skip_venv_setup = skip_venv_setup
        self._lock = threading.RLock()
        self._apps: dict[str, ManagedApp] = {
            slug: ManagedApp(spec=spec, log_path=cfg.local_logs_dir / f"app_{slug}.log")
            for slug, spec in apps.items()
        }
        self._stop_event = threading.Event()
        self._watchdog = threading.Thread(target=self._idle_watchdog_loop, name="app-idle-watchdog", daemon=True)
        self._watchdog.start()

    def close(self) -> None:
        self._stop_event.set()
        for slug in list(self._apps.keys()):
            try:
                self.stop_app(slug)
            except Exception:
                pass

    def get_spec(self, slug: str) -> AppSpec | None:
        ma = self._apps.get(slug)
        return ma.spec if ma else None

    def touch_activity(self, slug: str) -> None:
        with self._lock:
            ma = self._apps.get(slug)
            if ma:
                ma.last_active_ts = time.time()

    def list_apps(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        with self._lock:
            for slug, ma in self._apps.items():
                if ma.is_alive():
                    self._refresh_health_unlocked(ma)
                elif ma.state in ("running", "starting") and ma.proc is not None:
                    ma.state = "error" if (ma.proc.returncode or 0) != 0 else "stopped"
                    ma.pid = None
                out.append(ma.to_dict())
        return out

    def get_app_status(self, slug: str) -> dict[str, Any]:
        with self._lock:
            ma = self._apps.get(slug)
            if not ma:
                raise KeyError(f"Unknown app: {slug}")
            if ma.is_alive():
                self._refresh_health_unlocked(ma)
            return ma.to_dict()

    def _refresh_health_unlocked(self, ma: ManagedApp) -> bool:
        url = f"http://127.0.0.1:{ma.spec.port}{ma.spec.health_path}"
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if resp.status == 200:
                    import json

                    raw = resp.read().decode("utf-8", errors="ignore")
                    try:
                        ma.health_detail = json.loads(raw)
                    except Exception:
                        ma.health_detail = {"ok": True}
                    ma.state = "running"
                    return True
        except Exception:
            pass
        return False

    def plan_vram_evictions(self, target_slug: str) -> list[str]:
        """Determine which running apps (LRU first) must be unloaded to fit target_slug safely."""
        target = self._apps[target_slug].spec
        gpu = self.gpu_probe()

        running = [
            ma
            for slug, ma in self._apps.items()
            if slug != target_slug and (ma.is_alive() or ma.state in ("running", "starting"))
        ]
        if not running:
            return []

        # Sort LRU first (oldest last_active_ts evicted first)
        running.sort(key=lambda m: m.last_active_ts)

        evict: list[str] = []
        if target.exclusive_gpu:
            return [m.spec.slug for m in running]

        # Evict any currently running exclusive_gpu app first
        remaining: list[ManagedApp] = []
        for ma in running:
            if ma.spec.exclusive_gpu:
                evict.append(ma.spec.slug)
            else:
                remaining.append(ma)

        if not gpu.available or gpu.vram_total_gb <= 0:
            return evict

        # Estimate available VRAM both from real nvidia-smi free VRAM and declared app footprints
        declared_used = sum(m.spec.vram_gb for m in remaining)
        effective_used = max(gpu.vram_used_gb, declared_used)
        # Subtract footprints of apps already queued for eviction
        evicted_vram = sum(self._apps[s].spec.vram_gb for s in evict)
        projected_free = max(0.0, gpu.vram_total_gb - max(0.0, effective_used - evicted_vram))
        needed = target.vram_gb + self.cfg.vram_reserve_gb

        for ma in remaining:
            if projected_free >= needed:
                break
            evict.append(ma.spec.slug)
            projected_free += ma.spec.vram_gb

        return evict

    def _ensure_venv(self, ma: ManagedApp) -> Path:
        """Create/sync isolated uv venv inheriting Colab system-site-packages (preserving CUDA torch)."""
        if self._skip_venv_setup:
            return Path(os.sys.executable)

        venv_dir = self.cfg.local_venvs_dir / ma.spec.venv_name
        is_win = platform.system().lower() == "windows"
        py_bin = venv_dir / ("Scripts/python.exe" if is_win else "bin/python")

        if not py_bin.is_file():
            if shutil.which("uv"):
                subprocess.run(
                    ["uv", "venv", "--system-site-packages", str(venv_dir)],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
            else:
                subprocess.run(
                    [os.sys.executable, "-m", "venv", "--system-site-packages", str(venv_dir)],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )

        app_root = self._resolve_app_dir(ma.spec)
        req_file = app_root / "requirements.txt"
        pkgs = _filter_requirements(req_file) if req_file.is_file() else []
        pkgs.extend(ma.spec.extra_pip or [])

        if pkgs:
            digest = hashlib.sha256("\n".join(pkgs).encode("utf-8")).hexdigest()[:16]
            marker = venv_dir / ".deps_hash"
            if not marker.is_file() or marker.read_text(encoding="utf-8").strip() != digest:
                with ma.log_path.open("ab") as log_f:
                    log_f.write(f"\n[colab-hub] Installing app deps for {ma.spec.slug}: {pkgs}\n".encode("utf-8"))
                    if shutil.which("uv"):
                        cmd = ["uv", "pip", "install", "--python", str(py_bin), *pkgs]
                    else:
                        cmd = [str(py_bin), "-m", "pip", "install", "-q", *pkgs]
                    res = subprocess.run(cmd, stdout=log_f, stderr=subprocess.STDOUT, timeout=600)
                    if res.returncode != 0:
                        raise RuntimeError(f"Dependency install failed for {ma.spec.slug} (rc={res.returncode})")
                marker.write_text(digest, encoding="utf-8")

        return py_bin

    def _resolve_app_dir(self, spec: AppSpec) -> Path:
        p = Path(spec.app_dir)
        if p.is_absolute():
            return p
        return self.cfg.repo_root / p

    def _build_app_env(self, spec: AppSpec) -> dict[str, str]:
        env = dict(os.environ)
        work_dir = self.cfg.local_work_dir / spec.slug
        work_dir.mkdir(parents=True, exist_ok=True)
        env.update(
            {
                "HUB_PORT": str(self.cfg.port),
                "HUB_BASE_URL": f"http://127.0.0.1:{self.cfg.port}",
                "HUB_APP_SLUG": spec.slug,
                "HUB_ROOT_PATH": f"/app/{spec.slug}",
                "APP_PORT": str(spec.port),
                "HF_HOME": str(self.cfg.local_hf_cache_dir),
                "HF_HUB_ENABLE_HF_TRANSFER": "1",
                "HF_XET_HIGH_PERFORMANCE": "1",
                "HUB_MODELS_DIR": str(self.cfg.local_models_dir),
                "HUB_WORK_DIR": str(work_dir),
                "HUB_DRIVE_ROOT": str(self.cfg.drive_root),
                "HUB_NODE_ID": self.cfg.node.node_id,
                "PYTHONUNBUFFERED": "1",
            }
        )
        return env

    def start_app(self, slug: str, *, wait_http_seconds: float = 20.0) -> dict[str, Any]:
        with self._lock:
            ma = self._apps.get(slug)
            if not ma:
                raise KeyError(f"Unknown app: {slug}")
            if ma.is_alive():
                ma.last_active_ts = time.time()
                self._refresh_health_unlocked(ma)
                return {"app": ma.to_dict(), "evicted": [], "already_running": True}

            evicted = self.plan_vram_evictions(slug)
            for ev_slug in evicted:
                self.stop_app(ev_slug)

            ma.state = "installing"
            ma.last_error = ""

        # Install deps outside main lock so other endpoints stay responsive
        try:
            py_bin = self._ensure_venv(ma)
        except Exception as exc:
            with self._lock:
                ma.state = "error"
                ma.last_error = str(exc)
            raise

        app_dir = self._resolve_app_dir(ma.spec)
        entry = app_dir / ma.spec.entrypoint
        if not self._spawn_fn and not entry.is_file():
            with self._lock:
                ma.state = "error"
                ma.last_error = f"Entrypoint not found: {entry}"
            raise FileNotFoundError(ma.last_error)

        env = self._build_app_env(ma.spec)
        with self._lock:
            ma.state = "starting"
            ma.started_ts = time.time()
            ma.last_active_ts = ma.started_ts
            ma.health_detail = {}

            if self._spawn_fn:
                proc = self._spawn_fn(ma.spec, py_bin, env, ma.log_path)
            else:
                log_f = open(ma.log_path, "ab")
                kwargs: dict[str, Any] = {
                    "cwd": str(app_dir),
                    "env": env,
                    "stdout": log_f,
                    "stderr": subprocess.STDOUT,
                }
                if platform.system().lower() != "windows":
                    kwargs["start_new_session"] = True
                proc = subprocess.Popen([str(py_bin), str(entry)], **kwargs)
            ma.proc = proc
            ma.pid = proc.pid

        # Wait briefly for HTTP server bind (model weights load lazily or in background)
        deadline = time.time() + max(0.0, wait_http_seconds)
        while time.time() < deadline:
            if not ma.is_alive():
                with self._lock:
                    ma.state = "error"
                    ma.last_error = f"Process exited prematurely (rc={ma.proc.returncode if ma.proc else '?'})"
                break
            if self._refresh_health_unlocked(ma):
                break
            time.sleep(0.4)

        with self._lock:
            return {"app": ma.to_dict(), "evicted": evicted, "already_running": False}

    def stop_app(self, slug: str) -> dict[str, Any]:
        with self._lock:
            ma = self._apps.get(slug)
            if not ma:
                raise KeyError(f"Unknown app: {slug}")
            proc = ma.proc
            ma.state = "stopping"

        if proc is not None and proc.poll() is None:
            try:
                if platform.system().lower() != "windows":
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                else:
                    proc.terminate()
                proc.wait(timeout=10.0)
            except Exception:
                try:
                    if platform.system().lower() != "windows":
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    else:
                        proc.kill()
                    proc.wait(timeout=5.0)
                except Exception:
                    pass

        with self._lock:
            ma.proc = None
            ma.pid = None
            ma.state = "stopped"
            ma.health_detail = {}
            return ma.to_dict()

    def restart_app(self, slug: str) -> dict[str, Any]:
        self.stop_app(slug)
        return self.start_app(slug)

    def tail_logs(self, slug: str, lines: int = 120) -> str:
        ma = self._apps.get(slug)
        if not ma:
            raise KeyError(f"Unknown app: {slug}")
        if not ma.log_path.is_file():
            return ""
        text = ma.log_path.read_text(encoding="utf-8", errors="ignore")
        all_lines = text.splitlines()
        return "\n".join(all_lines[-max(1, min(lines, 1000)) :])

    def _idle_watchdog_loop(self) -> None:
        while not self._stop_event.wait(60.0):
            now = time.time()
            to_stop: list[str] = []
            with self._lock:
                for slug, ma in self._apps.items():
                    if not ma.is_alive():
                        continue
                    timeout_min = ma.spec.idle_unload_minutes or self.cfg.default_idle_unload_minutes
                    if timeout_min > 0 and ma.last_active_ts > 0 and (now - ma.last_active_ts) > timeout_min * 60:
                        # Skip unloading if app reports active busy job in health endpoint
                        if ma.health_detail.get("busy"):
                            ma.last_active_ts = now
                            continue
                        to_stop.append(slug)
            for slug in to_stop:
                try:
                    self.stop_app(slug)
                except Exception:
                    pass
