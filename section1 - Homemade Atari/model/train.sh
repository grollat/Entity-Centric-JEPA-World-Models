#!/usr/bin/env bash
# Train the homemade-Atari model end to end (perceptor -> world_model -> planner).
#   ./train.sh                                  # full pipeline, all games
#   ./train.sh --stage proposer
#   ./train.sh --stage controller --games pacman pong
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"          # .../section1 - Homemade Atari/model
S1="$(cd "$HERE/.." && pwd)"                   # .../section1 - Homemade Atari  (holds simulator/ + model/)
PROJ="$(cd "$S1/.." && pwd)"                   # project root (holds the venv)
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  if [ -x "$PROJ/ archive/.venv/bin/python" ]; then PY="$PROJ/ archive/.venv/bin/python"; else PY="python3"; fi
fi
export PYTHONPATH="$S1/simulator:$HERE"        # simulator packages (core/games/data) + model packages
export PYTORCH_ENABLE_MPS_FALLBACK=1
exec "$PY" "$HERE/pipeline.py" "$@"
