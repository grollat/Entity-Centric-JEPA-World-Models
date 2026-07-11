"""
Entry point that assembles the whole model, end to end:

    perceptor  (proposer → perceived slot seed)
        │  self-supervised keypoints, seed-gated on coverage
        ▼
    world_model (EntityJEPA binder → slot latents + occupancy field)
        │  binds the seed into a low-dim latent, rolls it forward
        ▼
    planner    (multi-channel value + AWR policy on the LATENT)
        │  plans on the world-model latent, plays the games
        ▼
    scoreboard vs random

Stages are independent so you can run/resume any one:
    python pipeline.py --stage all
    python pipeline.py --stage proposer
    python pipeline.py --stage world_model
    python pipeline.py --stage controller --games pacman pong

Checkpoints live in model/checkpoints/ (proposer_unified.pt, wm_unified.pt) — the perceptor and world_model read
them from there. Requires the sibling `simulator` package on PYTHONPATH (train.sh sets it up).
"""
from __future__ import annotations
import os, sys, argparse, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                                          # so `utils`, `config`, `perceptor`, ... import
CKPT_DIR = os.path.join(HERE, "checkpoints")
GAMES5 = ("pong", "breakout", "combat", "space_invaders", "pacman")


def stage_proposer(games=GAMES5, seeds=(0, 1, 2), steps=5000):
    """Train the seeded, coverage-gated proposer over all games → checkpoints/proposer_unified.pt."""
    from perceptor.train import train_gated
    print("\n=== [1/3] perceptor: proposer (seeded + coverage-gated) ===", flush=True)
    os.makedirs(CKPT_DIR, exist_ok=True)
    train_gated(seeds=seeds, steps=steps, games=tuple(games),
                ckpt=os.path.join(CKPT_DIR, "proposer_unified.pt"), K=16)


def stage_world_model(steps=6000, n_eps=40):
    """Train the unified EntityJEPA world model on the perceived seed (all games mixed) → checkpoints/wm_unified.pt."""
    from world_model.world_model import train_unified
    print("\n=== [2/3] world_model: unified EntityJEPA binder ===", flush=True)
    train_unified(steps=steps, n_eps=n_eps)


def stage_controller(games=GAMES5):
    """Train the multi-channel value + AWR policy on the world-model LATENT and score vs random."""
    from planner.controller import run
    print("\n=== [3/3] planner: value + AWR policy on the latent ===", flush=True)
    run(list(games))


def main():
    ap = argparse.ArgumentParser(description="Homemade-Atari model pipeline (perceptor → world_model → planner).")
    ap.add_argument("--stage", default="all", choices=["all", "proposer", "world_model", "controller"])
    ap.add_argument("--games", nargs="*", default=list(GAMES5))
    ap.add_argument("--proposer-steps", type=int, default=5000)
    ap.add_argument("--wm-steps", type=int, default=6000)
    a = ap.parse_args()
    t0 = time.time()
    if a.stage in ("all", "proposer"):
        stage_proposer(a.games, steps=a.proposer_steps)
    if a.stage in ("all", "world_model"):
        stage_world_model(steps=a.wm_steps)
    if a.stage in ("all", "controller"):
        stage_controller(a.games)
    print(f"\nDONE ({time.time()-t0:.0f}s) — stage={a.stage}", flush=True)


if __name__ == "__main__":
    main()
