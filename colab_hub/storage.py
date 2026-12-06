"""Two-tier storage: local NVMe SQLite index + lock-free sharded Google Drive persistence & node heartbeats."""

from __future__ import annotations

import json
import mimetypes
import os
import queue
import shutil
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import HEARTBEAT_TTL_SECONDS, HubConfig, list_live_nodes

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS assets (
    id TEXT PRIMARY KEY,
    app_slug TEXT NOT NULL,
    node_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    filename TEXT NOT NULL,
    rel_path TEXT NOT NULL,
    local_path TEXT DEFAULT '',
    drive_path TEXT DEFAULT '',
    mime_type TEXT DEFAULT 'application/octet-stream',
    size_bytes INTEGER DEFAULT 0,
    width INTEGER DEFAULT 0,
    height INTEGER DEFAULT 0,
    duration_sec REAL DEFAULT 0.0,
    prompt TEXT DEFAULT '',
    params_json TEXT DEFAULT '{}',
    created_ts REAL NOT NULL,
    synced_to_drive INTEGER DEFAULT 0,
    sync_error TEXT DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_assets_created ON assets(created_ts DESC);
CREATE INDEX IF NOT EXISTS idx_assets_app ON assets(app_slug, created_ts DESC);
"""


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{uuid.uuid4().hex[:6]}.tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _guess_kind(filename: str, mime_type: str) -> str:
    ext = Path(filename).suffix.lower()
    if mime_type.startswith("image/") or ext in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
        return "image"
    if mime_type.startswith("video/") or ext in (".mp4", ".webm", ".mov", ".mkv"):
        return "video"
    if mime_type.startswith("audio/") or ext in (".wav", ".mp3", ".flac", ".ogg", ".m4a"):
        return "audio"
    return "file"


class AssetStore:
    """Manages fast NVMe SQLite asset metadata, async Drive archival, cross-GPU shard merging, and heartbeats."""

    def __init__(self, cfg: HubConfig) -> None:
        self.cfg = cfg
        self.cfg.ensure_dirs()
        self.db_path = self.cfg.local_root / "hub.sqlite"
        self._lock = threading.RLock()
        self._sync_queue: queue.Queue[str] = queue.Queue()
        self._stop_event = threading.Event()
        self._shard_offsets: dict[str, int] = {}

        self._init_db()
        self.refresh_from_drive()

        self._sync_thread = threading.Thread(target=self._sync_worker, name="drive-asset-sync", daemon=True)
        self._sync_thread.start()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_db(self) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.executescript(SCHEMA_SQL)

    def close(self) -> None:
        self._stop_event.set()
        self._sync_queue.put("")
        self._sync_thread.join(timeout=3.0)

    def _node_shard_path(self) -> Path:
        return self.cfg.drive_meta_dir / f"assets_{self.cfg.node.node_id}.jsonl"

    def refresh_from_drive(self) -> int:
        """Incrementally ingest all nodes' JSONL shards from Google Drive into local SQLite."""
        if not self.cfg.drive_available or not self.cfg.drive_meta_dir.is_dir():
            return 0
        ingested = 0
        with self._lock:
            with self._connect() as conn:
                for shard in sorted(self.cfg.drive_meta_dir.glob("assets_*.jsonl")):
                    key = str(shard)
                    try:
                        size = shard.stat().st_size
                    except OSError:
                        continue
                    offset = self._shard_offsets.get(key, 0)
                    if size < offset:
                        offset = 0
                    if size == offset:
                        continue
                    try:
                        with shard.open("rb") as f:
                            f.seek(offset)
                            chunk = f.read()
                            self._shard_offsets[key] = f.tell()
                    except OSError:
                        continue

                    for raw_line in chunk.splitlines():
                        line = raw_line.decode("utf-8", errors="ignore").strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if rec.get("op") == "delete" and rec.get("id"):
                            conn.execute("DELETE FROM assets WHERE id = ?", (str(rec["id"]),))
                            continue
                        if not rec.get("id") or not rec.get("rel_path"):
                            continue
                        drive_path = str(self.cfg.drive_outputs_dir / rec["rel_path"])
                        conn.execute(
                            """
                            INSERT INTO assets (
                                id, app_slug, node_id, kind, filename, rel_path,
                                local_path, drive_path, mime_type, size_bytes,
                                width, height, duration_sec, prompt, params_json,
                                created_ts, synced_to_drive, sync_error
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, '')
                            ON CONFLICT(id) DO UPDATE SET
                                drive_path = excluded.drive_path,
                                synced_to_drive = 1,
                                size_bytes = COALESCE(NULLIF(excluded.size_bytes, 0), assets.size_bytes)
                            """,
                            (
                                str(rec["id"]),
                                str(rec.get("app_slug", "unknown")),
                                str(rec.get("node_id", "unknown")),
                                str(rec.get("kind", "file")),
                                str(rec.get("filename", Path(rec["rel_path"]).name)),
                                str(rec["rel_path"]),
                                "",
                                drive_path,
                                str(rec.get("mime_type", "application/octet-stream")),
                                int(rec.get("size_bytes", 0)),
                                int(rec.get("width", 0)),
                                int(rec.get("height", 0)),
                                float(rec.get("duration_sec", 0.0)),
                                str(rec.get("prompt", "")),
                                json.dumps(rec.get("params") or {}, ensure_ascii=False),
                                float(rec.get("created_ts", time.time())),
                            ),
                        )
                        ingested += 1
        return ingested

    def register_asset(
        self,
        *,
        app_slug: str,
        local_path: str | Path,
        prompt: str = "",
        params: dict[str, Any] | None = None,
        kind: str = "",
        width: int = 0,
        height: int = 0,
        duration_sec: float = 0.0,
        asset_id: str = "",
        sync_now: bool = False,
    ) -> dict[str, Any]:
        """Register a locally produced file immediately and queue async atomic Drive sync."""
        src = Path(local_path).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Asset file not found: {src}")

        aid = asset_id or uuid.uuid4().hex[:16]
        now = time.time()
        ym = datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y-%m")
        filename = src.name
        mime_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        eff_kind = kind or _guess_kind(filename, mime_type)
        size_bytes = src.stat().st_size
        rel_path = f"{app_slug}/{ym}/{filename}"
        drive_path = str(self.cfg.drive_outputs_dir / rel_path) if self.cfg.drive_available else ""

        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO assets (
                        id, app_slug, node_id, kind, filename, rel_path,
                        local_path, drive_path, mime_type, size_bytes,
                        width, height, duration_sec, prompt, params_json,
                        created_ts, synced_to_drive, sync_error
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, '')
                    """,
                    (
                        aid,
                        app_slug,
                        self.cfg.node.node_id,
                        eff_kind,
                        filename,
                        rel_path,
                        str(src),
                        drive_path,
                        mime_type,
                        size_bytes,
                        int(width),
                        int(height),
                        float(duration_sec),
                        prompt,
                        json.dumps(params or {}, ensure_ascii=False),
                        now,
                    ),
                )

        if self.cfg.drive_available:
            if sync_now:
                self._sync_single(aid)
            else:
                self._sync_queue.put(aid)

        return self.get_asset(aid) or {}

    def _sync_worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                aid = self._sync_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            if not aid:
                continue
            self._sync_single(aid)

    def _sync_single(self, asset_id: str) -> bool:
        rec = self.get_asset(asset_id)
        if not rec or not self.cfg.drive_available:
            return False
        local_p = Path(rec["local_path"]) if rec.get("local_path") else None
        if not local_p or not local_p.is_file():
            return False
        drive_dst = self.cfg.drive_outputs_dir / rec["rel_path"]

        last_err = ""
        for attempt in range(5):
            try:
                _atomic_copy(local_p, drive_dst)
                self._append_drive_shard(
                    {
                        "op": "add",
                        "id": rec["id"],
                        "app_slug": rec["app_slug"],
                        "node_id": rec["node_id"],
                        "kind": rec["kind"],
                        "filename": rec["filename"],
                        "rel_path": rec["rel_path"],
                        "mime_type": rec["mime_type"],
                        "size_bytes": rec["size_bytes"],
                        "width": rec["width"],
                        "height": rec["height"],
                        "duration_sec": rec["duration_sec"],
                        "prompt": rec["prompt"],
                        "params": rec["params"],
                        "created_ts": rec["created_ts"],
                    }
                )
                with self._lock:
                    with self._connect() as conn:
                        conn.execute(
                            "UPDATE assets SET synced_to_drive = 1, drive_path = ?, sync_error = '' WHERE id = ?",
                            (str(drive_dst), asset_id),
                        )
                return True
            except Exception as exc:
                last_err = str(exc)
                time.sleep(min(2.0 * (attempt + 1), 8.0))

        with self._lock:
            with self._connect() as conn:
                conn.execute("UPDATE assets SET sync_error = ? WHERE id = ?", (last_err[:300], asset_id))
        return False

    def _append_drive_shard(self, record: dict[str, Any]) -> None:
        if not self.cfg.drive_available:
            return
        shard = self._node_shard_path()
        shard.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._lock:
            with shard.open("a", encoding="utf-8") as f:
                f.write(line)
                f.flush()

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        try:
            d["params"] = json.loads(d.pop("params_json", "{}") or "{}")
        except Exception:
            d["params"] = {}
        d["synced_to_drive"] = bool(d.get("synced_to_drive"))
        d["file_url"] = f"/api/assets/{d['id']}/file"
        d["download_url"] = f"/api/assets/{d['id']}/file?download=1"
        return d

    def get_asset(self, asset_id: str) -> dict[str, Any] | None:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute("SELECT * FROM assets WHERE id = ?", (asset_id,)).fetchone()
        return self._row_to_dict(row) if row else None

    def list_assets(
        self,
        *,
        app_slug: str = "",
        kind: str = "",
        query: str = "",
        limit: int = 50,
        offset: int = 0,
        refresh: bool = False,
    ) -> dict[str, Any]:
        if refresh:
            self.refresh_from_drive()
        clauses = []
        args: list[Any] = []
        if app_slug:
            clauses.append("app_slug = ?")
            args.append(app_slug)
        if kind:
            clauses.append("kind = ?")
            args.append(kind)
        if query:
            clauses.append("(prompt LIKE ? OR filename LIKE ?)")
            q = f"%{query}%"
            args.extend([q, q])
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        lim = max(1, min(int(limit), 200))
        off = max(0, int(offset))

        with self._lock:
            with self._connect() as conn:
                total = conn.execute(f"SELECT COUNT(*) FROM assets {where}", args).fetchone()[0]
                rows = conn.execute(
                    f"SELECT * FROM assets {where} ORDER BY created_ts DESC LIMIT ? OFFSET ?",
                    args + [lim, off],
                ).fetchall()
        return {
            "total": int(total),
            "limit": lim,
            "offset": off,
            "items": [self._row_to_dict(r) for r in rows],
        }

    def resolve_asset_file(self, asset_id: str) -> tuple[Path | None, dict[str, Any] | None]:
        rec = self.get_asset(asset_id)
        if not rec:
            self.refresh_from_drive()
            rec = self.get_asset(asset_id)
        if not rec:
            return None, None
        for candidate in (rec.get("local_path"), rec.get("drive_path")):
            if candidate:
                p = Path(candidate)
                if p.is_file():
                    return p, rec
        return None, rec

    def delete_asset(self, asset_id: str) -> bool:
        rec = self.get_asset(asset_id)
        if not rec:
            return False
        for candidate in (rec.get("local_path"), rec.get("drive_path")):
            if candidate:
                try:
                    Path(candidate).unlink(missing_ok=True)
                except OSError:
                    pass
        with self._lock:
            with self._connect() as conn:
                conn.execute("DELETE FROM assets WHERE id = ?", (asset_id,))
        self._append_drive_shard({"op": "delete", "id": asset_id, "deleted_ts": time.time()})
        return True

    def sync_stats(self) -> dict[str, Any]:
        with self._lock:
            with self._connect() as conn:
                total = conn.execute("SELECT COUNT(*) FROM assets").fetchone()[0]
                synced = conn.execute("SELECT COUNT(*) FROM assets WHERE synced_to_drive = 1").fetchone()[0]
                pending = conn.execute("SELECT COUNT(*) FROM assets WHERE synced_to_drive = 0").fetchone()[0]
        return {
            "drive_available": self.cfg.drive_available,
            "drive_root": str(self.cfg.drive_root),
            "total_assets": int(total),
            "synced_assets": int(synced),
            "pending_sync": int(pending),
            "queue_depth": self._sync_queue.qsize(),
        }

    # ---- Multi-GPU Cluster Heartbeat ----

    def write_heartbeat(self, info: dict[str, Any]) -> None:
        if not self.cfg.drive_available:
            return
        self.cfg.drive_nodes_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "node_id": self.cfg.node.node_id,
            "instance_id": self.cfg.node.instance_id,
            "is_primary": self.cfg.node.is_primary,
            "cf_hostname": self.cfg.node.cf_hostname,
            "cf_url": f"https://{self.cfg.node.cf_hostname}" if self.cfg.node.cf_hostname else "",
            "ts_hostname": self.cfg.node.ts_hostname,
            "port": self.cfg.port,
            "updated_ts": time.time(),
            **info,
        }
        target = self.cfg.drive_nodes_dir / f"{self.cfg.node.node_id}.json"
        tmp = target.with_suffix(".json.tmp")
        try:
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, target)
        except OSError:
            pass

    def remove_heartbeat(self) -> None:
        if not self.cfg.drive_available:
            return
        target = self.cfg.drive_nodes_dir / f"{self.cfg.node.node_id}.json"
        try:
            if target.is_file():
                data = json.loads(target.read_text(encoding="utf-8"))
                if data.get("instance_id") == self.cfg.node.instance_id:
                    target.unlink(missing_ok=True)
        except Exception:
            pass

    def list_cluster_nodes(self, ttl: float = HEARTBEAT_TTL_SECONDS) -> list[dict[str, Any]]:
        live = list_live_nodes(self.cfg.drive_nodes_dir, ttl=ttl) if self.cfg.drive_available else {}
        nodes: list[dict[str, Any]] = []
        for nid, info in sorted(live.items(), key=lambda kv: (0 if kv[0] == "main" else 1, kv[0])):
            entry = dict(info)
            entry["is_self"] = nid == self.cfg.node.node_id and info.get("instance_id") == self.cfg.node.instance_id
            nodes.append(entry)
        if not any(n.get("is_self") for n in nodes):
            nodes.insert(
                0,
                {
                    "node_id": self.cfg.node.node_id,
                    "instance_id": self.cfg.node.instance_id,
                    "is_primary": self.cfg.node.is_primary,
                    "cf_hostname": self.cfg.node.cf_hostname,
                    "cf_url": f"https://{self.cfg.node.cf_hostname}" if self.cfg.node.cf_hostname else "",
                    "ts_hostname": self.cfg.node.ts_hostname,
                    "port": self.cfg.port,
                    "updated_ts": time.time(),
                    "is_self": True,
                },
            )
        return nodes
