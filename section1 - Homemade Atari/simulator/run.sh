#!/usr/bin/env bash
# Play a homemade-Atari game.
#   ./run.sh <game> [--auto] [--fps N] [--seed S] [--scale PX]
#   games: pong | breakout | combat | space_invaders | pacman
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"          # .../section1 - Homemade Atari/simulator
PROJ="$(cd "$HERE/../.." && pwd)"              # project root (holds the venv)
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  if [ -x "$PROJ/ archive/.venv/bin/python" ]; then PY="$PROJ/ archive/.venv/bin/python"; else PY="python3"; fi
fi
export PYTHONPATH="$HERE"
exec "$PY" "$HERE/play.py" "$@"
