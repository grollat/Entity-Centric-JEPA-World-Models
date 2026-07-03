"""
Combat build-1 MILESTONE — retrain the binder on the FUSED+TRACKED seed (prechecks passed: localization <1×
moving & still, swap 53→35%, still/slow no-regression OK; the one caveat — Pong fast-ball correspondence — is
on a CLOSED game and documented), then run the standard DECORRELATED separation gate. Tanks first (the
ENTANGLED→BOUND test; baseline tank/opp ENTANGLED, gap ≤ 0); shells are the next extension.

Reuses combat_core's binder/dataset/gate verbatim, swapping ONLY the seed (drop-in FusedTrackerSeed) and the
checkpoint/output paths — the binder architecture + recipe weights are untouched (FROZEN).

    python -m portability.combat_gbind_fused --train --gate
"""
from __future__ import annotations
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import portability.combat_core as cc
from portability.fused_seed import FusedTrackerSeed

HERE = os.path.dirname(os.path.abspath(__file__))
cc.CKPT = os.path.join(HERE, "entity_jepa_combat_fused.pt")
cc.OUTNPZ = os.path.join(os.path.dirname(HERE), "results", "combat_gbind_fused.npz")


def _fused_seed(dev):
    return FusedTrackerSeed(dev, cc.TRANSP, num_actions=cc.NUM_ACTIONS, max_tracks=4)


cc._seed = _fused_seed                      # swap the seed; binder + recipe weights FROZEN


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--train", action="store_true"); ap.add_argument("--gate", action="store_true")
    ap.add_argument("--steps", type=int, default=2000); a = ap.parse_args()
    if a.train:
        cc.train(steps=a.steps)
    if a.gate:
        cc.gate()
