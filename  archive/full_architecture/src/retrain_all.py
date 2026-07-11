"""FA.2 — retrain all 4 phase games through the ONE unified full architecture (M1 4-ch binder + M2 orientation +
efference head + W3 field coupling), then run the BFO eval per game. One code path; per-game only config differs."""
from __future__ import annotations
import os, sys, time
sys.argv = ["x"]
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "probe"))
import world_model as WM
import world_model_eval as EV

GAMES = ["pong", "breakout", "combat", "space_invaders"]

if __name__ == "__main__":
    only = sys.argv[1:] if len(sys.argv) > 1 else GAMES
    for g in only:
        t0 = time.time()
        print(f"\n{'='*70}\n=== TRAIN {g} ===\n{'='*70}", flush=True)
        WM.train(g)
        print(f"\n=== EVAL {g} ({time.time()-t0:.0f}s total) ===", flush=True)
        try:
            EV.run(g)
        except Exception as e:
            print(f"  [{g}] EVAL FAILED: {e}", flush=True)
    print("\nALL DONE", flush=True)
