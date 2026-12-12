#!/usr/bin/env bash
# Dataset Studio's own .venv (2026-12-12): Pillow, then optionally DINOv2 for the
# look score (requirements-look.txt, CPU torch, about 250 MB).
#   ./install.sh        create or update .venv, ask about DINOv2 (when interactive)
#   ./install.sh look   add DINOv2 without asking
#   ./install.sh auto   called by run.sh on the first start
cd "$(dirname "$0")"
MODE="$1"
if [ ! -x .venv/bin/python ]; then
  echo "Creating Dataset Studio's .venv ..."
  made=""
  for v in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$v" >/dev/null 2>&1 && "$v" -m venv .venv >/dev/null 2>&1; then made="$v"; break; fi
  done
  [ -z "$made" ] && { echo "Python 3.10+ with venv not found"; exit 1; }
  echo ".venv created with $made"
fi
.venv/bin/python -m pip install --upgrade pip -q || true
.venv/bin/python -m pip install -r requirements.txt -q || { echo "pip failed"; exit 1; }
[ -f config.json ] || cp config-sample.json config.json
if .venv/bin/python -c "import torch, transformers" >/dev/null 2>&1; then
  echo "DINOv2 look score: available"
  exit 0
fi
look=""
[ "$MODE" = "look" ] && look=y
if [ -z "$look" ] && [ -t 0 ]; then
  echo
  echo "Optional: DINOv2 scores object and concept datasets on their shapes (CPU, about 250 MB)."
  echo "Without it the look score uses colour and texture only."
  read -r -p "Install DINOv2 now? [y/N] " look
fi
if [ "$look" = "y" ] || [ "$look" = "Y" ]; then
  .venv/bin/python -m pip install -r requirements-look.txt \
    || echo "DINOv2 install failed: the look score stays on colour and texture"
else
  echo "Skipped: run ./install.sh look any time to add it."
fi
