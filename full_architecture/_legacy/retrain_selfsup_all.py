"""Self-supervised (perceived-seed) world model — retrain ALL 5 games from scratch with the CURRENT code.

Invariant: any change to the shared model path (here: the _ori_read elongation cap that fixed combat's ORI-inf →
NaN) requires retraining EVERY game with that identical code, so no checkpoint is a pre-change artifact and the
oracle-vs-perceived BFO comparison is apples-to-apples. No reusing earlier-run checkpoints. train + BFO eval per
game; one code path, per-game only config differs."""
from __future__ import annotations
import os, sys, time
sys.argv = ["x"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import world_model as WM
import world_model_eval as EV

GAMES = ["pong", "breakout", "combat", "space_invaders", "pacman"]

if __name__ == "__main__":
    T0 = time.time()
    for g in GAMES:
        t0 = time.time()
        print(f"\n{'='*70}\n=== TRAIN {g} (self-supervised / perceived seed, ori-cap fix) ===\n{'='*70}", flush=True)
        WM.train(g)
        print(f"\n=== EVAL {g} ({time.time()-t0:.0f}s train+eval) ===", flush=True)
        try:
            EV.run(g)
        except Exception as e:
            print(f"  [{g}] EVAL FAILED: {e}", flush=True)
    print(f"\nALL DONE ({time.time()-T0:.0f}s total)", flush=True)
