#!/usr/bin/env bash
# Dataset Studio runs in ITS OWN .venv, made on the first start (2026-12-12), not in
# an engine's venv; the neighbours stay a last resort, said.
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || ./install.sh auto
PY=.venv/bin/python
if [ ! -x "$PY" ]; then
  PY=python3
  [ -x ../crispz-klein/.venv/bin/python ] && PY=../crispz-klein/.venv/bin/python
  echo "WARNING: no .venv for Dataset Studio (install.sh failed): running on $PY"
fi
$PY -c "import PIL" 2>/dev/null || { echo "Pillow missing for $PY: run ./install.sh"; exit 1; }
exec $PY ds_server.py "$@"
