#!/usr/bin/env bash
# Evaluate / visualize the trained model. Outputs -> eval/results/
#   ./eval.sh bfo [game]            # BFO scorecard  -> BFO_SCORECARD_<game>.md
#   ./eval.sh gif [game] [seed]     # per-slot GIF   -> <game>_slots_<seed>.gif
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"          # section1/eval
S1="$(cd "$HERE/.." && pwd)"                   # section1  (holds simulator/ model/ eval/)
PROJ="$(cd "$S1/.." && pwd)"                   # project root (holds the venv)
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  if [ -x "$PROJ/ archive/.venv/bin/python" ]; then PY="$PROJ/ archive/.venv/bin/python"; else PY="python3"; fi
fi
export PYTHONPATH="$S1/simulator:$S1/model:$HERE"
export PYTORCH_ENABLE_MPS_FALLBACK=1
cmd="${1:-bfo}"; shift || true
case "$cmd" in
  bfo) exec "$PY" "$HERE/world_model_eval.py" "$@" ;;
  gif) exec "$PY" "$HERE/inspect_slots_gif.py" "$@" ;;
  *)   echo "usage: ./eval.sh {bfo|gif} [game] [seed]"; exit 1 ;;
esac
