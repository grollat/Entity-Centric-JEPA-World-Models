#!/usr/bin/env bash
# Generate training datasets -> simulator/data/<game>/<timestamp>/{meta.json,records.npz,transitions.npz}
#   ./generate.sh                         # every game, 200 episodes, random policy
#   ./generate.sh --game pacman --episodes 500 --policy tracking --max-steps 800
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PROJ="$(cd "$HERE/../.." && pwd)"
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  if [ -x "$PROJ/ archive/.venv/bin/python" ]; then PY="$PROJ/ archive/.venv/bin/python"; else PY="python3"; fi
fi
export PYTHONPATH="$HERE"
exec "$PY" -m data.record "$@"
