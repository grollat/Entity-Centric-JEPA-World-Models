"""Train ONE cross-game world model on all 5 games MIXED (NS=12, unified 6-action vocab, K=16 unified proposer with
colour-distinct pacman ghosts) and run the BFO scorecard PER GAME on that single model. Cleans results/ first.

Prereq: model/checkpoints/proposer_unified.pt must exist (train via train_proposer.train(..., K=16)).

    PYTORCH_ENABLE_MPS_FALLBACK=1 ../../.venv/bin/python retrain_unified.py
"""
from __future__ import annotations
import os, sys, time, glob, shutil
sys.argv = ["x"]
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "model"))
sys.path.insert(0, os.path.join(_HERE, "probe"))
import world_model as WM
import world_model_eval as EV

RESULTS = os.path.join(os.path.dirname(_HERE), "results")
GAMES = list(WM.GAMES5)


def clean_results():
    os.makedirs(RESULTS, exist_ok=True)
    for f in glob.glob(os.path.join(RESULTS, "*")):
        shutil.rmtree(f) if os.path.isdir(f) else os.remove(f)
    print(f"cleaned results/ ({RESULTS})", flush=True)


if __name__ == "__main__":
    clean_results()
    T0 = time.time()
    print(f"\n{'='*70}\n=== TRAIN unified cross-game world model (5 games mixed, NS=12) ===\n{'='*70}", flush=True)
    WM.train_unified(steps=6000, n_eps=40, games=GAMES)          # sets WM.UNIFIED=True, saves wm_unified.pt
    WM.UNIFIED = True                                            # eval loads the single wm_unified.pt for every game
    for g in GAMES:
        t0 = time.time()
        print(f"\n=== EVAL {g} on the UNIFIED model ===", flush=True)
        try:
            EV.run(g)
        except Exception as e:
            print(f"  [{g}] EVAL FAILED: {e}", flush=True)
        print(f"  ({g} eval {time.time()-t0:.0f}s)", flush=True)
    print(f"\nALL DONE ({time.time()-T0:.0f}s total)", flush=True)
