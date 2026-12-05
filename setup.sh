#!/usr/bin/env bash
# Zero-friction setup helper for Roshi's Transcription MCP (Linux / macOS).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_PLUGIN=0
SKIP_NEMO=0
SKIP_MODELS=0

for arg in "$@"; do
  case "$arg" in
    --install-plugin) INSTALL_PLUGIN=1 ;;
    --skip-nemo) SKIP_NEMO=1 ;;
    --skip-models) SKIP_MODELS=1 ;;
  esac
done

echo "==> Checking Python..."
PYTHON_BIN="$(command -v python3 || command -v python)"
echo "    Found: $PYTHON_BIN"

echo "==> Checking NeMo-Speech.cpp runtime..."
if ! command -v nemo-speech >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/nemo-speech" ]; then
  if [ "$SKIP_NEMO" -eq 0 ]; then
    echo "    Installing NVIDIA NeMo-Speech.cpp via official installer..."
    curl -fsSL https://github.com/NVIDIA/NeMo-Speech.cpp/raw/main/scripts/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  else
    echo "    Warning: nemo-speech not found (skipped via --skip-nemo)."
  fi
fi

if [ "$INSTALL_PLUGIN" -eq 1 ]; then
  TARGET="$HOME/.gemini/config/plugins/roshi-transcription-mcp"
  echo "==> Installing plugin to $TARGET ..."
  mkdir -p "$TARGET"
  for item in plugin.json mcp_config.json pyproject.toml README.md LICENSE bootstrap_mcp.py run_mcp.py setup.ps1 setup.sh assets rules skills diarization_mcp; do
    if [ -e "$REPO_ROOT/$item" ]; then
      rm -rf "$TARGET/$item"
      cp -R "$REPO_ROOT/$item" "$TARGET/$item"
    fi
  done
  find "$TARGET" -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
fi

echo "==> Pre-warming Python venv (mcp, reportlab, python-docx, imageio-ffmpeg)..."
VENV_DIR="$HOME/.cache/roshi-transcription-mcp/venv"
if [ ! -x "$VENV_DIR/bin/python" ]; then
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi
"$VENV_DIR/bin/python" -m pip install --quiet --upgrade pip
"$VENV_DIR/bin/python" -m pip install --quiet "mcp>=2.0.0" "reportlab>=4.2.0" "python-docx>=1.1.0" "imageio-ffmpeg>=0.5.1"
printf "ok\n" > "$VENV_DIR/.deps_ready_v2"

if [ "$SKIP_MODELS" -eq 0 ]; then
  echo "==> Ensuring required models are cached..."
  PYTHONPATH="$REPO_ROOT" "$VENV_DIR/bin/python" -m diarization_mcp.cli setup --profile dual --no-nemo --no-ffmpeg >/dev/null || true
fi

echo "All set!"
