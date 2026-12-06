#!/usr/bin/env bash
# One-line launcher for Colab Hub (single-GPU & multi-GPU auto-cluster).
# Usage in a Google Colab cell (after mounting Google Drive):
#   !curl -fsSL https://raw.githubusercontent.com/liaoqiaochunfengchuijiuxing/colab-hub/main/scripts/boot.sh | bash
# Or pass flags:
#   !curl -fsSL https://raw.githubusercontent.com/liaoqiaochunfengchuijiuxing/colab-hub/main/scripts/boot.sh | bash -s -- --node auto

set -euo pipefail

DEFAULT_REPO_URL="https://github.com/liaoqiaochunfengchuijiuxing/colab-hub.git"
REPO_URL="${COLAB_HUB_REPO:-}"
INSTALL_DIR="${COLAB_HUB_DIR:-/content/colab-hub}"
DRIVE_REPO_DIR="${COLAB_HUB_DRIVE_REPO:-/content/drive/MyDrive/colab_hub/repo}"
DRIVE_HUB_YAML="${COLAB_HUB_YAML:-/content/drive/MyDrive/colab_hub/config/hub.yaml}"

# Auto-read optional repo_url from user's Drive hub.yaml if COLAB_HUB_REPO is unset
if [ -z "$REPO_URL" ] && [ -f "$DRIVE_HUB_YAML" ]; then
  REPO_URL="$(python3 -c '
import sys, yaml
try:
    d = yaml.safe_load(open(sys.argv[1], encoding="utf-8")) or {}
    print((d.get("hub") or {}).get("repo_url", "") or "")
except Exception:
    pass
' "$DRIVE_HUB_YAML" 2>/dev/null || true)"
fi

if [ -z "$REPO_URL" ]; then
  REPO_URL="$DEFAULT_REPO_URL"
fi

if [ -n "$REPO_URL" ]; then
  if [ -d "$INSTALL_DIR/.git" ]; then
    echo "[colab-hub] Updating existing repo in $INSTALL_DIR ..."
    git -C "$INSTALL_DIR" pull --ff-only || true
  else
    echo "[colab-hub] Cloning $REPO_URL -> $INSTALL_DIR ..."
    rm -rf "$INSTALL_DIR"
    git clone --depth 1 "$REPO_URL" "$INSTALL_DIR"
  fi
elif [ -d "$INSTALL_DIR/colab_hub" ]; then
  echo "[colab-hub] Using existing installation in $INSTALL_DIR"
elif [ -d "$DRIVE_REPO_DIR/colab_hub" ]; then
  echo "[colab-hub] Syncing repo from Google Drive ($DRIVE_REPO_DIR) -> $INSTALL_DIR ..."
  mkdir -p "$INSTALL_DIR"
  cp -r "$DRIVE_REPO_DIR/." "$INSTALL_DIR/"
else
  echo "[colab-hub] ERROR: Set COLAB_HUB_REPO=https://github.com/<USER>/colab-hub.git or place repo in $INSTALL_DIR" >&2
  exit 1
fi

# Install uv if missing for fast isolated sub-app venv provisioning
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1 || true
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

# Optional aria2c for direct URL multi-connection downloads
if ! command -v aria2c >/dev/null 2>&1 && command -v apt-get >/dev/null 2>&1; then
  apt-get -qq update >/dev/null 2>&1 && apt-get -qq install -y aria2 >/dev/null 2>&1 || true
fi

exec python3 "$INSTALL_DIR/scripts/launch.py" "$@"
