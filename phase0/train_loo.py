"""
GENERALIZATION (held-out GAME) — leave-one-out retrain. Train the front-end (proposer + associator) on TWO games
and evaluate V1/V2 on the THIRD, which it has NEVER seen. This is the real cross-game generality claim — held-out
GAME, not held-out data (the v1v2_crossgame completeness run was the latter). If V1/V2 on the held-out game ≈ the
joint (completeness) numbers, ONE learned front-end generalizes to a new game ⇒ the per-game seed scaffold is
retired and paper §2.2 is rewritten to the single learned front-end.

    python train_loo.py breakout      # hold out breakout (train on combat+pong), retrain, then eval

Saves proposer_loo_<game>.pt / associator_loo_<game>.pt so the joint front-end (proposer.pt) is untouched.
"""
from __future__ import annotations
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_proposer, train_associator
import v1v2_crossgame
ALL = ["combat", "pong", "breakout"]


def run(heldout="breakout"):
    train_games = tuple(g for g in ALL if g != heldout)
    pck = f"proposer_loo_{heldout}.pt"; ack = f"associator_loo_{heldout}.pt"
    print(f"### LEAVE-ONE-OUT: train front-end on {train_games}, hold out '{heldout}' ###", flush=True)
    if not os.path.exists(os.path.join(train_proposer.HERE, pck)):
        train_proposer.train(steps=2500, games=train_games, ckpt=pck)
    if not os.path.exists(os.path.join(train_associator.HERE, ack)):
        train_associator.train(steps=1500, games=train_games, prop_ckpt=pck, ckpt=ack)
    print(f"\n### EVAL on HELD-OUT GAME '{heldout}' with the LOO front-end ###", flush=True)
    v1v2_crossgame.run(games=(heldout,), prop_ckpt=pck, assoc_ckpt=ack,
                       tag=f"GENERALIZATION — HELD-OUT GAME (front-end trained on {'+'.join(train_games)}, never saw {heldout})")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "breakout")
