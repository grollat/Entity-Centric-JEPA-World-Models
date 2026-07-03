#!/usr/bin/env bash
# start.sh — launch the canonical simulator's interactive player.
#
#   ./simulator/start.sh                 # play pong (default)
#   ./simulator/start.sh breakout        # play a specific game
#   ./simulator/start.sh combat --auto   # watch a random rollout (no keyboard)
#
# Games: pong · breakout · combat · space_invaders · pacman
# Controls: arrow keys = move · space = fire · n = new episode · q = quit
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"

# prefer the repo's virtualenv; fall back to whatever python3 is on PATH.
if [ -x "$ROOT/.venv/bin/python" ]; then
    PY="$ROOT/.venv/bin/python"
else
    PY="$(command -v python3 || command -v python)"
fi

export PYTORCH_ENABLE_MPS_FALLBACK=1
exec "$PY" "$HERE/play.py" "$@"
