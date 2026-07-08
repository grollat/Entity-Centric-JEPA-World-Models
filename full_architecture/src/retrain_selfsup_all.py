"""Retrain ALL 5 world models from scratch (self-supervised, channel-stable perceived seed) + BFO eval each.

Any change to the shared model path (perception/seed/world-model) requires retraining EVERY game with the SAME code,
so the oracle-vs-perceived comparison stays apples-to-apples — no reused pre-change checkpoints. Cleans
`full_architecture/results/` first so results always reflect the CURRENT architecture (never a mix of runs).

    PYTORCH_ENABLE_MPS_FALLBACK=1 ../../.venv/bin/python retrain_selfsup_all.py
"""
from __future__ import annotations
import os, sys, time, glob, shutil
sys.argv = ["x"]
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "model"))                 # model/ code (world_model, perception, ...)
sys.path.insert(0, os.path.join(_HERE, "probe"))                 # probe/ code (world_model_eval)
import world_model as WM
import world_model_eval as EV

RESULTS = os.path.join(os.path.dirname(_HERE), "results")        # full_architecture/results
GAMES = ["pong", "breakout", "combat", "space_invaders", "pacman"]


def clean_results():
    """Wipe every file/dir under RESULTS so a new architecture run never mixes with stale scorecards/gifs."""
    os.makedirs(RESULTS, exist_ok=True)
    for f in glob.glob(os.path.join(RESULTS, "*")):
        shutil.rmtree(f) if os.path.isdir(f) else os.remove(f)
    print(f"cleaned results/ ({RESULTS})", flush=True)


if __name__ == "__main__":
    clean_results()
    T0 = time.time()
    for g in GAMES:
        t0 = time.time()
        print(f"\n{'='*70}\n=== TRAIN {g} (self-supervised / channel-stable perceived seed) ===\n{'='*70}", flush=True)
        WM.train(g)
        print(f"\n=== EVAL {g} ({time.time()-t0:.0f}s train+eval) ===", flush=True)
        try:
            EV.run(g)
        except Exception as e:
            print(f"  [{g}] EVAL FAILED: {e}", flush=True)
    print(f"\nALL DONE ({time.time()-T0:.0f}s total)", flush=True)
