"""Concurrent multi-engine model & resource download center for Colab Hub."""

from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .catalog import ModelFileSpec, ModelPackageSpec
from .config import HubConfig, save_user_preferences


@dataclass
class DownloadJob:
    job_id: str
    package_id: str
    title: str
    kind: str  # "hf_snapshot" | "hf_files" | "url" | "drive"
    status: str = "queued"  # queued | running | completed | failed | cancelled
    total_bytes: int = 0
    downloaded_bytes: int = 0
    speed_bps: float = 0.0
    current_file: str = ""
    target_path: str = ""
    save_to_drive: bool = False
    error: str = ""
    created_ts: float = field(default_factory=time.time)
    started_ts: float = 0.0
    finished_ts: float = 0.0
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def to_dict(self) -> dict[str, Any]:
        pct = 0.0
        if self.total_bytes > 0:
            pct = min(100.0, round(self.downloaded_bytes * 100.0 / self.total_bytes, 2))
        elif self.status == "completed":
            pct = 100.0
        eta_sec = 0.0
        if self.status == "running" and self.speed_bps > 1024 and self.total_bytes > self.downloaded_bytes:
            eta_sec = round((self.total_bytes - self.downloaded_bytes) / self.speed_bps, 1)
        return {
            "job_id": self.job_id,
            "package_id": self.package_id,
            "title": self.title,
            "kind": self.kind,
            "status": self.status,
            "total_bytes": self.total_bytes,
            "downloaded_bytes": self.downloaded_bytes,
            "progress_pct": pct,
            "speed_mb_s": round(self.speed_bps / (1024 * 1024), 2),
            "eta_sec": eta_sec,
            "current_file": self.current_file,
            "target_path": self.target_path,
            "save_to_drive": self.save_to_drive,
            "error": self.error,
            "created_ts": self.created_ts,
            "started_ts": self.started_ts,
            "finished_ts": self.finished_ts,
        }


def _hf_headers() -> dict[str, str]:
    headers = {"User-Agent": "colab-hub/0.1"}
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    if tok.strip():
        headers["Authorization"] = f"Bearer {tok.strip()}"
    return headers


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            p = Path(root) / fn
            try:
                if not p.is_symlink():
                    total += p.stat().st_size
            except OSError:
                pass
    return total


def _probe_remote_file(url: str, headers: dict[str, str], timeout: float = 30.0) -> tuple[int, bool]:
    """Return (content_length, supports_range) via HEAD (with fallback GET Range: bytes=0-0)."""
    req = urllib.request.Request(url, headers=headers, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            cl = int(resp.headers.get("Content-Length") or 0)
            accept_ranges = "bytes" in (resp.headers.get("Accept-Ranges") or "").lower()
            if cl > 0:
                return cl, accept_ranges
    except Exception:
        pass

    r_headers = dict(headers)
    r_headers["Range"] = "bytes=0-0"
    req = urllib.request.Request(url, headers=r_headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        cr = resp.headers.get("Content-Range") or ""
        if "/" in cr:
            total = int(cr.split("/")[-1])
            return total, True
        cl = int(resp.headers.get("Content-Length") or 0)
        return cl, False


def download_file_range_concurrent(
    *,
    url: str,
    dest: Path,
    expected_size: int = 0,
    headers: dict[str, str] | None = None,
    connections: int = 32,
    chunk_size_mb: int = 64,
    cancel_event: threading.Event | None = None,
    on_bytes: Any = None,
) -> Path:
    """High-speed concurrent fresh-URL HTTP Range downloader using os.pwrite (defeats single-URL throttling)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    hdrs = dict(headers or {})
    cancel = cancel_event or threading.Event()

    if dest.is_file():
        actual = dest.stat().st_size
        if (expected_size > 0 and actual == expected_size) or (expected_size == 0 and actual > 0):
            if on_bytes:
                on_bytes(actual)
            return dest

    remote_size, supports_range = _probe_remote_file(url, hdrs)
    total_size = expected_size or remote_size

    part_path = dest.with_name(dest.name + ".part")
    # Small files or servers without Range -> single stream
    if not supports_range or total_size <= 16 * 1024 * 1024 or connections <= 1:
        req = urllib.request.Request(url, headers=hdrs, method="GET")
        with urllib.request.urlopen(req, timeout=120) as resp, part_path.open("wb") as out:
            while True:
                if cancel.is_set():
                    raise RuntimeError("cancelled")
                buf = resp.read(1024 * 1024)
                if not buf:
                    break
                out.write(buf)
                if on_bytes:
                    on_bytes(len(buf))
        os.replace(part_path, dest)
        return dest

    # Pre-allocate .part file
    fd = os.open(str(part_path), os.O_CREAT | os.O_RDWR | getattr(os, "O_BINARY", 0), 0o644)
    try:
        os.ftruncate(fd, total_size)
        chunk_bytes = max(4 * 1024 * 1024, chunk_size_mb * 1024 * 1024)
        # Ensure enough slices to utilize worker connections well on medium files
        if total_size // chunk_bytes < min(connections, 8):
            chunk_bytes = max(4 * 1024 * 1024, total_size // max(1, min(connections, 16)))

        ranges: list[tuple[int, int]] = []
        pos = 0
        while pos < total_size:
            end = min(total_size - 1, pos + chunk_bytes - 1)
            ranges.append((pos, end))
            pos = end + 1

        write_lock = threading.Lock()

        def _fetch_chunk(start: int, end: int) -> None:
            for attempt in range(4):
                if cancel.is_set():
                    raise RuntimeError("cancelled")
                try:
                    c_hdrs = dict(hdrs)
                    c_hdrs["Range"] = f"bytes={start}-{end}"
                    req = urllib.request.Request(url, headers=c_hdrs, method="GET")
                    offset = start
                    with urllib.request.urlopen(req, timeout=90) as resp:
                        while True:
                            if cancel.is_set():
                                raise RuntimeError("cancelled")
                            buf = resp.read(512 * 1024)
                            if not buf:
                                break
                            if hasattr(os, "pwrite"):
                                os.pwrite(fd, buf, offset)
                            else:
                                with write_lock:
                                    os.lseek(fd, offset, os.SEEK_SET)
                                    os.write(fd, buf)
                            offset += len(buf)
                            if on_bytes:
                                on_bytes(len(buf))
                    if offset != end + 1:
                        raise IOError(f"short chunk read: got {offset - start}, expected {end - start + 1}")
                    return
                except Exception:
                    if cancel.is_set() or attempt == 3:
                        raise
                    time.sleep(min(2.0 * (attempt + 1), 6.0))

        workers = min(max(1, connections), len(ranges))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_fetch_chunk, s, e) for s, e in ranges]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()
    finally:
        os.close(fd)

    if cancel.is_set():
        part_path.unlink(missing_ok=True)
        raise RuntimeError("cancelled")

    os.replace(part_path, dest)
    return dest


class DownloadManager:
    """Orchestrates concurrent model/resource downloads, Drive staging, and user default prefetch lists."""

    def __init__(self, cfg: HubConfig, packages: dict[str, ModelPackageSpec]) -> None:
        self.cfg = cfg
        self.packages = packages
        self.cfg.ensure_dirs()
        self._lock = threading.RLock()
        self._jobs: dict[str, DownloadJob] = {}
        self._active_by_pkg: dict[str, str] = {}
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=cfg.max_concurrent_jobs,
            thread_name_prefix="hub-dl",
        )
        self._markers_dir = cfg.local_models_dir / ".installed"
        self._markers_dir.mkdir(parents=True, exist_ok=True)

    def shutdown(self) -> None:
        with self._lock:
            for job in self._jobs.values():
                job.cancel_event.set()
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _package_file_path(self, pkg: ModelPackageSpec, fspec: ModelFileSpec) -> Path:
        base = self.cfg.local_models_dir / (pkg.target_subdir or pkg.id)
        if fspec.subdir:
            return base / fspec.subdir / Path(fspec.filename).name
        return base / Path(fspec.filename).name

    def _hf_snapshot_cache_dir(self, repo_id: str) -> Path:
        safe = "models--" + repo_id.replace("/", "--")
        return self.cfg.local_hf_cache_dir / "hub" / safe

    def is_package_installed(self, package_id: str) -> bool:
        pkg = self.packages.get(package_id)
        if not pkg:
            return False
        if pkg.kind == "hf_files":
            if not pkg.files:
                return False
            for fspec in pkg.files:
                p = self._package_file_path(pkg, fspec)
                if not p.is_file():
                    return False
                if fspec.size_bytes > 0 and p.stat().st_size < int(fspec.size_bytes * 0.99):
                    return False
            return True

        if pkg.kind == "hf_snapshot":
            marker = self._markers_dir / f"{pkg.id}.json"
            if marker.is_file():
                try:
                    info = json.loads(marker.read_text(encoding="utf-8"))
                    snap = Path(info.get("snapshot_dir", ""))
                    if snap.is_dir():
                        return True
                except Exception:
                    pass
            # Also detect pre-populated HF cache (e.g. reused runtime)
            repo_dir = self._hf_snapshot_cache_dir(pkg.repo_id)
            snaps = repo_dir / "snapshots"
            if snaps.is_dir():
                for snap in snaps.iterdir():
                    if snap.is_dir() and (
                        (snap / "model_index.json").is_file() or (snap / "config.json").is_file()
                    ):
                        blobs = repo_dir / "blobs"
                        has_incomplete = bool(blobs.is_dir() and any(blobs.glob("*.incomplete")))
                        if not has_incomplete:
                            return True
            return False

        marker = self._markers_dir / f"{pkg.id}.json"
        return marker.is_file()

    def get_default_packages(self) -> list[str]:
        with self._lock:
            return list(self.cfg.default_packages)

    def set_default_packages(self, package_ids: list[str]) -> list[str]:
        valid = [pid for pid in dict.fromkeys(package_ids) if pid in self.packages]
        with self._lock:
            self.cfg.default_packages = valid
        save_user_preferences(self.cfg, {"downloads": {"default_packages": valid}})
        return valid

    def list_packages_status(self) -> list[dict[str, Any]]:
        defaults = set(self.get_default_packages())
        out: list[dict[str, Any]] = []
        with self._lock:
            for pid, pkg in self.packages.items():
                item = pkg.to_dict()
                item["installed"] = self.is_package_installed(pid)
                item["is_default"] = pid in defaults
                active_jid = self._active_by_pkg.get(pid)
                item["active_job"] = self._jobs[active_jid].to_dict() if active_jid in self._jobs else None
                out.append(item)
        return out

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.created_ts, reverse=True)
            return [j.to_dict() for j in jobs]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.to_dict() if job else None

    def disk_usage(self) -> dict[str, Any]:
        du = shutil.disk_usage(self.cfg.local_root)
        return {
            "local_root": str(self.cfg.local_root),
            "total_gb": round(du.total / (1024**3), 2),
            "used_gb": round(du.used / (1024**3), 2),
            "free_gb": round(du.free / (1024**3), 2),
            "hf_cache_gb": round(_dir_size_bytes(self.cfg.local_hf_cache_dir) / (1024**3), 2),
            "models_gb": round(_dir_size_bytes(self.cfg.local_models_dir) / (1024**3), 2),
        }

    def start_package_download(
        self,
        package_id: str,
        *,
        save_to_drive: bool | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        pkg = self.packages.get(package_id)
        if not pkg:
            raise KeyError(f"Unknown package_id: {package_id}")

        with self._lock:
            existing_jid = self._active_by_pkg.get(package_id)
            if existing_jid and existing_jid in self._jobs:
                ex = self._jobs[existing_jid]
                if ex.status in ("queued", "running"):
                    return ex.to_dict()

            if not force and self.is_package_installed(package_id):
                done = DownloadJob(
                    job_id=f"installed-{package_id}",
                    package_id=package_id,
                    title=pkg.name,
                    kind=pkg.kind,
                    status="completed",
                    total_bytes=int(pkg.approx_gb * (1024**3)),
                    downloaded_bytes=int(pkg.approx_gb * (1024**3)),
                    started_ts=time.time(),
                    finished_ts=time.time(),
                )
                return done.to_dict()

            total_bytes = sum(f.size_bytes for f in pkg.files) if pkg.files else int(pkg.approx_gb * (1024**3))
            job = DownloadJob(
                job_id=uuid.uuid4().hex[:12],
                package_id=package_id,
                title=pkg.name,
                kind=pkg.kind,
                total_bytes=total_bytes,
                save_to_drive=pkg.save_to_drive_default if save_to_drive is None else bool(save_to_drive),
            )
            self._jobs[job.job_id] = job
            self._active_by_pkg[package_id] = job.job_id

        self._executor.submit(self._run_package_job, job, pkg)
        return job.to_dict()

    def start_custom_download(
        self,
        *,
        kind: str,
        source: str,
        filename: str = "",
        target_subdir: str = "custom",
        revision: str = "main",
        save_to_drive: bool = False,
    ) -> dict[str, Any]:
        """Queue an ad-hoc download: kind='hf_snapshot' | 'hf_file' | 'url' | 'drive'."""
        src = source.strip()
        if not src:
            raise ValueError("source is required")
        job = DownloadJob(
            job_id=uuid.uuid4().hex[:12],
            package_id=f"custom:{uuid.uuid4().hex[:6]}",
            title=filename or src,
            kind=kind,
            save_to_drive=save_to_drive,
        )
        with self._lock:
            self._jobs[job.job_id] = job
        self._executor.submit(self._run_custom_job, job, src, filename, target_subdir, revision)
        return job.to_dict()

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return False
            job.cancel_event.set()
            if job.status == "queued":
                job.status = "cancelled"
                job.finished_ts = time.time()
            return True

    def delete_package_cache(self, package_id: str) -> bool:
        pkg = self.packages.get(package_id)
        if not pkg:
            return False
        removed = False
        if pkg.kind == "hf_files":
            for fspec in pkg.files:
                p = self._package_file_path(pkg, fspec)
                if p.is_file() or p.is_symlink():
                    p.unlink(missing_ok=True)
                    removed = True
        elif pkg.kind == "hf_snapshot":
            repo_dir = self._hf_snapshot_cache_dir(pkg.repo_id)
            if repo_dir.is_dir():
                shutil.rmtree(repo_dir, ignore_errors=True)
                removed = True
        marker = self._markers_dir / f"{pkg.id}.json"
        if marker.is_file():
            marker.unlink(missing_ok=True)
            removed = True
        return removed

    def run_default_prefetch(self) -> list[dict[str, Any]]:
        """Start background downloads for all user-configured default packages not yet installed."""
        started: list[dict[str, Any]] = []
        for pid in self.get_default_packages():
            if pid in self.packages and not self.is_package_installed(pid):
                started.append(self.start_package_download(pid))
        return started

    # ---- Worker implementations ----

    def _run_package_job(self, job: DownloadJob, pkg: ModelPackageSpec) -> None:
        if job.cancel_event.is_set():
            job.status = "cancelled"
            job.finished_ts = time.time()
            return
        job.status = "running"
        job.started_ts = time.time()
        try:
            if pkg.kind == "hf_files":
                self._exec_hf_files(job, pkg)
            elif pkg.kind == "hf_snapshot":
                self._exec_hf_snapshot(job, pkg)
            elif pkg.kind == "url":
                dest = self.cfg.local_models_dir / (pkg.target_subdir or pkg.id) / Path(pkg.url.split("?")[0]).name
                self._exec_url_download(job, pkg.url, dest)
                self._write_marker(pkg.id, {"path": str(dest)})
            else:
                raise ValueError(f"Unsupported package kind: {pkg.kind}")

            if job.cancel_event.is_set():
                job.status = "cancelled"
            else:
                job.status = "completed"
                if job.total_bytes > 0:
                    job.downloaded_bytes = max(job.downloaded_bytes, job.total_bytes)
        except Exception as exc:
            if job.cancel_event.is_set() or "cancelled" in str(exc).lower():
                job.status = "cancelled"
            else:
                job.status = "failed"
                job.error = str(exc)
        finally:
            job.finished_ts = time.time()
            with self._lock:
                if self._active_by_pkg.get(pkg.id) == job.job_id:
                    self._active_by_pkg.pop(pkg.id, None)

    def _exec_hf_files(self, job: DownloadJob, pkg: ModelPackageSpec) -> None:
        byte_lock = threading.Lock()
        last_ts = time.time()
        last_bytes = 0

        def _on_bytes(n: int) -> None:
            nonlocal last_ts, last_bytes
            with byte_lock:
                job.downloaded_bytes += n
                now = time.time()
                dt = now - last_ts
                if dt >= 0.5:
                    job.speed_bps = (job.downloaded_bytes - last_bytes) / dt
                    last_ts = now
                    last_bytes = job.downloaded_bytes

        hdrs = _hf_headers()
        for fspec in pkg.files:
            if job.cancel_event.is_set():
                raise RuntimeError("cancelled")
            job.current_file = fspec.filename
            dest = self._package_file_path(pkg, fspec)
            url = f"https://huggingface.co/{fspec.repo_id}/resolve/{fspec.revision}/{fspec.filename}"
            download_file_range_concurrent(
                url=url,
                dest=dest,
                expected_size=fspec.size_bytes,
                headers=hdrs,
                connections=self.cfg.range_connections,
                chunk_size_mb=self.cfg.chunk_size_mb,
                cancel_event=job.cancel_event,
                on_bytes=_on_bytes,
            )
            if job.save_to_drive and self.cfg.drive_available:
                drive_dst = self.cfg.drive_models_dir / (pkg.target_subdir or pkg.id) / fspec.subdir / dest.name
                drive_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dest, drive_dst)

        target_dir = self.cfg.local_models_dir / (pkg.target_subdir or pkg.id)
        job.target_path = str(target_dir)
        self._write_marker(pkg.id, {"target_dir": str(target_dir)})

    def _exec_hf_snapshot(self, job: DownloadJob, pkg: ModelPackageSpec) -> None:
        os.environ["HF_HOME"] = str(self.cfg.local_hf_cache_dir)
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"

        from huggingface_hub import snapshot_download  # lazy import

        repo_cache = self._hf_snapshot_cache_dir(pkg.repo_id)
        job.current_file = pkg.repo_id
        done_flag = threading.Event()

        def _monitor() -> None:
            prev_bytes = _dir_size_bytes(repo_cache)
            prev_ts = time.time()
            while not done_flag.wait(1.0):
                cur = _dir_size_bytes(repo_cache)
                now = time.time()
                dt = max(0.1, now - prev_ts)
                job.downloaded_bytes = cur
                job.speed_bps = max(0.0, (cur - prev_bytes) / dt)
                prev_bytes = cur
                prev_ts = now

        mon = threading.Thread(target=_monitor, daemon=True)
        mon.start()
        try:
            snap_dir = snapshot_download(
                repo_id=pkg.repo_id,
                revision=pkg.revision,
                cache_dir=str(self.cfg.local_hf_cache_dir / "hub"),
                allow_patterns=pkg.allow_patterns or None,
                max_workers=16,
            )
            job.target_path = str(snap_dir)
            job.downloaded_bytes = _dir_size_bytes(repo_cache)
            job.total_bytes = max(job.total_bytes, job.downloaded_bytes)
            self._write_marker(pkg.id, {"repo_id": pkg.repo_id, "snapshot_dir": str(snap_dir)})
        finally:
            done_flag.set()
            mon.join(timeout=2.0)

    def _exec_url_download(self, job: DownloadJob, url: str, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        job.current_file = dest.name
        if shutil.which("aria2c"):
            cmd = [
                "aria2c",
                "-x",
                "16",
                "-s",
                "16",
                "-k",
                "1M",
                "--continue=true",
                "--allow-overwrite=true",
                "-d",
                str(dest.parent),
                "-o",
                dest.name,
                url,
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            while proc.poll() is None:
                if job.cancel_event.is_set():
                    proc.terminate()
                    raise RuntimeError("cancelled")
                if dest.is_file():
                    job.downloaded_bytes = dest.stat().st_size
                time.sleep(0.5)
            if proc.returncode == 0 and dest.is_file():
                job.target_path = str(dest)
                job.downloaded_bytes = dest.stat().st_size
                job.total_bytes = max(job.total_bytes, job.downloaded_bytes)
                return

        # Fallback to built-in multi-connection Range downloader
        byte_lock = threading.Lock()
        last_ts = time.time()
        last_b = 0

        def _on_bytes(n: int) -> None:
            nonlocal last_ts, last_b
            with byte_lock:
                job.downloaded_bytes += n
                now = time.time()
                dt = now - last_ts
                if dt >= 0.5:
                    job.speed_bps = (job.downloaded_bytes - last_b) / dt
                    last_ts = now
                    last_b = job.downloaded_bytes

        download_file_range_concurrent(
            url=url,
            dest=dest,
            headers={"User-Agent": "colab-hub/0.1"},
            connections=min(16, self.cfg.range_connections),
            chunk_size_mb=min(32, self.cfg.chunk_size_mb),
            cancel_event=job.cancel_event,
            on_bytes=_on_bytes,
        )
        job.target_path = str(dest)
        job.total_bytes = max(job.total_bytes, dest.stat().st_size)

    def _run_custom_job(
        self,
        job: DownloadJob,
        source: str,
        filename: str,
        target_subdir: str,
        revision: str,
    ) -> None:
        job.status = "running"
        job.started_ts = time.time()
        try:
            if job.kind == "hf_snapshot":
                temp_pkg = ModelPackageSpec(
                    id=job.package_id,
                    name=job.title,
                    description="",
                    kind="hf_snapshot",
                    approx_gb=0.0,
                    app_slug="custom",
                    repo_id=source,
                    revision=revision,
                )
                self._exec_hf_snapshot(job, temp_pkg)
            elif job.kind == "hf_file":
                if not filename:
                    raise ValueError("filename is required for kind='hf_file'")
                temp_pkg = ModelPackageSpec(
                    id=job.package_id,
                    name=job.title,
                    description="",
                    kind="hf_files",
                    approx_gb=0.0,
                    app_slug="custom",
                    repo_id=source,
                    target_subdir=target_subdir or "custom",
                    files=[ModelFileSpec(repo_id=source, filename=filename, revision=revision)],
                )
                self._exec_hf_files(job, temp_pkg)
            elif job.kind == "url":
                fname = filename or Path(source.split("?")[0]).name or f"download_{job.job_id}"
                dest = self.cfg.local_models_dir / (target_subdir or "custom") / fname
                self._exec_url_download(job, source, dest)
                if job.save_to_drive and self.cfg.drive_available:
                    drive_dst = self.cfg.drive_models_dir / (target_subdir or "custom") / fname
                    drive_dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(dest, drive_dst)
            elif job.kind == "drive":
                src_path = Path(source)
                if not src_path.is_absolute():
                    src_path = self.cfg.drive_models_dir / source
                if not src_path.exists():
                    raise FileNotFoundError(f"Drive source not found: {src_path}")
                dest = self.cfg.local_models_dir / (target_subdir or "custom") / (filename or src_path.name)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if src_path.is_file():
                    job.total_bytes = src_path.stat().st_size
                    shutil.copy2(src_path, dest)
                    job.downloaded_bytes = job.total_bytes
                else:
                    shutil.copytree(src_path, dest, dirs_exist_ok=True)
                    job.downloaded_bytes = _dir_size_bytes(dest)
                    job.total_bytes = job.downloaded_bytes
                job.target_path = str(dest)
            else:
                raise ValueError(f"Unsupported custom download kind: {job.kind}")

            job.status = "cancelled" if job.cancel_event.is_set() else "completed"
        except Exception as exc:
            job.status = "cancelled" if job.cancel_event.is_set() else "failed"
            job.error = str(exc)
        finally:
            job.finished_ts = time.time()

    def _write_marker(self, package_id: str, payload: dict[str, Any]) -> None:
        marker = self._markers_dir / f"{package_id}.json"
        marker.write_text(
            json.dumps({"package_id": package_id, "installed_ts": time.time(), **payload}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
