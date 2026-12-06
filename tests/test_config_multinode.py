"""Tests for layered config, multi-GPU auto node allocation, Drive preference saving & zero-secret scan."""

from __future__ import annotations

import json
import time
from pathlib import Path

from colab_hub.config import (
    REPO_ROOT,
    allocate_node_id,
    discover_existing_network_defaults,
    load_hub_config,
    resolve_node_identity,
    save_user_preferences,
)


def test_multinode_allocation_and_stale_reclaim(tmp_path: Path) -> None:
    nodes_dir = tmp_path / "nodes"
    nodes_dir.mkdir()
    now = 1000.0

    # Empty cluster -> claims main
    assert allocate_node_id("auto", nodes_dir, "vm-1", now=now) == "main"

    # Active main -> next VM gets gpu2
    (nodes_dir / "main.json").write_text(
        json.dumps({"node_id": "main", "instance_id": "vm-1", "updated_ts": now - 10}),
        encoding="utf-8",
    )
    assert allocate_node_id("auto", nodes_dir, "vm-2", now=now) == "gpu2"

    # Same VM restarting reuses main
    assert allocate_node_id("auto", nodes_dir, "vm-1", now=now) == "main"

    # Active main + gpu2 -> third VM gets gpu3
    (nodes_dir / "gpu2.json").write_text(
        json.dumps({"node_id": "gpu2", "instance_id": "vm-2", "updated_ts": now - 5}),
        encoding="utf-8",
    )
    assert allocate_node_id("auto", nodes_dir, "vm-3", now=now) == "gpu3"

    # Stale main (>90s) is reclaimed automatically
    (nodes_dir / "main.json").write_text(
        json.dumps({"node_id": "main", "instance_id": "vm-old", "updated_ts": now - 300}),
        encoding="utf-8",
    )
    assert allocate_node_id("auto", nodes_dir, "vm-4", now=now) == "main"

    # Explicit node id sanitized
    assert allocate_node_id("GPU_Render 01", nodes_dir, "vm-5", now=now) == "gpu-render-01"


def test_multinode_flat_subdomain_and_drive_discovery(tmp_path: Path) -> None:
    net_dir = tmp_path / "tailscale_colab"
    cf_dir = net_dir / "cloudflared"
    cf_dir.mkdir(parents=True)
    (cf_dir / "meta_colab-demo.json").write_text(
        json.dumps({"tunnel_id": "1111", "tunnel_name": "colab-demo", "hostname": "colab.example.org"}),
        encoding="utf-8",
    )

    discovered = discover_existing_network_defaults(net_dir)
    assert discovered["cf_primary_hostname"] == "colab.example.org"
    assert discovered["cf_base_domain"] == "example.org"
    assert discovered["cf_subdomain_prefix"] == "colab"

    main_id = resolve_node_identity("main", "vm-1", {}, discovered)
    assert main_id.cf_hostname == "colab.example.org"
    assert main_id.cf_tunnel_name == "colab-demo"
    assert main_id.ts_state_name == "tailscaled.state"
    assert main_id.is_primary is True

    # Secondary GPU uses flat 1st-level subdomain (covered by *.example.org SSL) and separate state file
    gpu2_id = resolve_node_identity("gpu2", "vm-2", {}, discovered)
    assert gpu2_id.cf_hostname == "colab2.example.org"
    assert gpu2_id.cf_tunnel_name == "colab-gpu2"
    assert gpu2_id.ts_state_name == "tailscaled-gpu2.state"
    assert gpu2_id.is_primary is False


def test_layered_config_and_save_preferences(tmp_path: Path) -> None:
    drive_root = tmp_path / "drive" / "colab_hub"
    local_root = tmp_path / "local_runtime"
    net_dir = tmp_path / "drive" / "tailscale_colab"
    (tmp_path / "drive").mkdir()

    cfg = load_hub_config(
        drive_root=drive_root,
        local_root=local_root,
        network_state_dir=net_dir,
        instance_id="test-vm-1",
    )
    assert cfg.default_packages == ["qwen-image-21"]
    assert cfg.autostart_apps == []
    assert cfg.cf_protocol == "http2"

    save_user_preferences(cfg, {"downloads": {"default_packages": ["qwen-image-21", "h3-common"]}})
    cfg2 = load_hub_config(
        drive_root=drive_root,
        local_root=local_root,
        network_state_dir=net_dir,
        instance_id="test-vm-1",
    )
    assert cfg2.default_packages == ["qwen-image-21", "h3-common"]


def test_public_repo_has_zero_private_leaks() -> None:
    """Guarantee zero personal domains, private Tailscale IPs, or secrets exist in public repo files."""
    # Construct sensitive patterns dynamically so the test file itself doesn't embed them literally
    forbidden = [
        "linxiq" + ".com",
        "100.119." + "192.46",
        "colab-" + "live2d",
        "shu72",
        "BEGIN PRIVATE KEY",
        "tskey-auth-",
    ]
    skip_dirs = {".git", "__pycache__", ".pytest_cache", "venv", ".venv"}
    for path in REPO_ROOT.rglob("*"):
        if any(part in skip_dirs for part in path.parts) or not path.is_file():
            continue
        if path.resolve() == Path(__file__).resolve():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for needle in forbidden:
            assert needle not in text, f"Found private string '{needle}' in public file {path}"


def test_all_python_files_and_notebooks_parse_cleanly() -> None:
    """Verify every Python script (including sub-apps & launcher) and Colab notebook is valid syntax."""
    import ast

    skip_dirs = {".git", "__pycache__", ".pytest_cache", "venv", ".venv"}
    for py_file in REPO_ROOT.rglob("*.py"):
        if any(part in skip_dirs for part in py_file.parts):
            continue
        ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))

    nb_file = REPO_ROOT / "notebooks" / "Colab_Hub_Launcher.ipynb"
    assert nb_file.is_file()
    nb = json.loads(nb_file.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 2
