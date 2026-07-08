"""
REPRODUCE — one command to reproduce the whole 5-game ladder through the ONE unified architecture.
For each game (pong · breakout · combat · space_invaders · pacman): train the world model, run the BFO scorecard,
and run the perception-only controller vs random. Prints the consolidated 5-game scorecard at the end.

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python full_architecture/reproduce.py           # all 5
    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python full_architecture/reproduce.py pong pacman  # a subset
Add --skip-train to reuse existing wm_<game>.pt / proposer checkpoints (evaluate + play only).
"""
from __future__ import annotations
import os, sys, time
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv_games = [a for a in sys.argv[1:] if not a.startswith("-")]
SKIP_TRAIN = "--skip-train" in sys.argv
sys.argv = ["x"]
sys.path.insert(0, os.path.join(_HERE,"model")); sys.path.insert(0, os.path.join(_HERE,"probe"))
import world_model as WM
import world_model_eval as EV
import perceived_controller as PC

GAMES = sys.argv_games or ["pong", "breakout", "combat", "space_invaders", "pacman"]


def main():
    rows = []
    for g in GAMES:
        t0 = time.time(); print(f"\n{'='*70}\n=== {g} ===\n{'='*70}", flush=True)
        if not SKIP_TRAIN:
            WM.train(g)                                          # train the unified world model → wm_<g>.pt
        bfo = EV.run(g)                                         # BFO scorecard (writes BFO_SCORECARD_<g>.md)
        r = PC.run_game(g, n_score=24)                         # perception-only controller vs random
        tot = r["win"] + r["loss"]
        rows.append((g, bfo.get("verdict", "?"), r["win"], tot, r["rand"]))
        print(f"=== {g} done ({time.time()-t0:.0f}s) ===", flush=True)

    L = ["# REPRODUCE — 5-game unified-architecture scorecard", "",
         "| game | world-model BFO | perceived WIN% vs random |", "|---|---|---|"]
    for g, v, w, tot, rand in rows:
        L.append(f"| {g} | {v} | {100*w/max(tot,1):.0f}% vs {100*rand/max(tot,1):.0f}% |")
    rep = "\n".join(L); print("\n" + rep)
    open(os.path.join(os.path.dirname(_HERE), "results", "REPRODUCE_SCORECARD.md"), "w").write(rep + "\n")


if __name__ == "__main__":
    main()
