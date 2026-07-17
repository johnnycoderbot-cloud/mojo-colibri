#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$ROOT/c/mio_env"
PYTHON="${PYTHON:-python3}"

"$PYTHON" -m venv "$VENV"
"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install -r "$ROOT/requirements/ai-runtime-portable.txt"
"$VENV/bin/python" "$ROOT/scripts/build-colibri-auto.py"
"$VENV/bin/python" "$ROOT/scripts/auto-route.py" adapters

printf '\nRun a model with:\n%s\n' \
  "$VENV/bin/python $ROOT/scripts/auto-route.py run <MODEL>"
