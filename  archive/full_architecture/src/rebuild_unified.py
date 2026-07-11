"""Rebuild the unified cross-game model end-to-end with VERSIONED results (nothing is deleted).

Steps: (1) archive the previous version's results + checkpoints under results/archive/<prev>/ and log the new
version; (2) retrain the K=16 unified proposer on all 5 games WITH the long-horizon motion-decorrelation term
(de-duplicates translating objects — pong/pacman; inert on combat where motion has no signal, so it can't make
combat worse); (3) retrain the unified world model on mixed data; (4) BFO per game; (5) regenerate the 5 GIFs.

    PYTORCH_ENABLE_MPS_FALLBACK=1 ../../.venv/bin/python rebuild_unified.py <new_version> "<change note>"
"""
from __future__ import annotations
import os, sys, time, glob, shutil, datetime
_ARGS = sys.argv[1:]                                             # capture CLI args BEFORE wiping argv for the train modules
sys.argv = ["x"]
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "model"))
sys.path.insert(0, os.path.join(_HERE, "probe"))
import world_model as WM
import world_model_eval as EV
import train_proposer as TP
import inspect_slots_gif as G

RESULTS = os.path.join(os.path.dirname(_HERE), "results")
CKPT = os.path.join(_HERE, "model", "checkpoints")
KEEP = {"archive", "VERSION", "VERSION_LOG.md"}                  # top-level results entries never archived


def version_archive(new_version, change):
    """Move the CURRENT results (scorecards, gifs) + the current unified checkpoints into results/archive/<prev>/,
    then set the new version and append VERSION_LOG.md. Nothing is deleted — previous versions are fully preserved.
    new_version : str — id for the run about to start.  change : str — one-line description for the log."""
    os.makedirs(RESULTS, exist_ok=True)
    vf = os.path.join(RESULTS, "VERSION")
    prev = open(vf).read().strip() if os.path.exists(vf) else "none"
    if prev != "none":
        arch = os.path.join(RESULTS, "archive", prev); os.makedirs(arch, exist_ok=True)
        for f in glob.glob(os.path.join(RESULTS, "*")):
            if os.path.basename(f) not in KEEP:
                shutil.move(f, os.path.join(arch, os.path.basename(f)))
        for ck in ("wm_unified.pt", "proposer_unified.pt"):     # preserve the previous version's MODEL too
            src = os.path.join(CKPT, ck)
            if os.path.exists(src):
                shutil.copy(src, os.path.join(arch, ck))
        print(f"archived previous version '{prev}' → results/archive/{prev}/ (results + checkpoints)", flush=True)
    open(vf, "w").write(new_version)
    with open(os.path.join(RESULTS, "VERSION_LOG.md"), "a") as log:
        tail = f" · previous `{prev}` → `archive/{prev}/`" if prev != "none" else " (first versioned run)"
        log.write(f"- **{new_version}** ({datetime.date.today()}) — {change}{tail}\n")
    print(f"version = {new_version}", flush=True)


if __name__ == "__main__":
    NEW = _ARGS[0] if len(_ARGS) > 0 else "unified-parsimony"
    CHANGE = _ARGS[1] if len(_ARGS) > 1 else "presence-gated transport + sparsity (learned keypoint count / de-dup)"
    T0 = time.time()
    version_archive(NEW, CHANGE)
    print(f"\n{'='*70}\n=== [1/3] proposer K=16 (all games) — SEEDED + coverage-gated seed selection ===\n{'='*70}", flush=True)
    TP.train_gated(seeds=(0, 1, 2), steps=5000, games=("pong", "breakout", "combat", "space_invaders", "pacman"),
                   ckpt=os.path.join(CKPT, "proposer_unified.pt"), K=16)
    print(f"\n{'='*70}\n=== [2/3] unified world model (5 games mixed, NS=12) ===\n{'='*70}", flush=True)
    WM.train_unified(steps=6000, n_eps=40)
    WM.UNIFIED = True
    for g in WM.GAMES5:
        print(f"\n=== EVAL {g} ===", flush=True)
        try:
            EV.run(g)
        except Exception as e:
            print(f"  [{g}] EVAL FAILED: {e}", flush=True)
    print(f"\n{'='*70}\n=== [3/3] per-slot GIFs ===\n{'='*70}", flush=True)
    for g in WM.GAMES5:
        G.ORACLE = False
        try:
            G.make(g, 92000)
        except Exception as e:
            print(f"  [{g}] GIF FAILED: {e}", flush=True)
    print(f"\nALL DONE ({time.time()-T0:.0f}s total) — version {NEW}", flush=True)
