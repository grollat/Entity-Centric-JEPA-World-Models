"""
STAGE 1 — optimistic, closed-loop, act-biased controller. Tests the reframe: the deployable wall is the DECISION
RULE (pessimistic open-loop argmax-V-MPC that only fires if the rollout confirms a clean hit → passive), NOT
precision. Evidence: oracle_rollout with a PERFECT transition still caps at 5/10 and sits passive.

This controller does NOT use the world-model rollout to confirm a hit. It acts OPTIMISTICALLY + CLOSED-LOOP on the
OBSERVED state (heading is in the state): turn to reduce the observed aim-error, FIRE when ROUGHLY aligned (within a
permissive τ), dodge on a rough incoming-shell check, re-decide every frame. NO laziness/deadband (that amplifies
passivity); commitment only. Closed-loop feedback substitutes for forward-model precision.

GATE 1: does it win on the SAME imprecise setting that gave vmpc 0/12? Sweep τ (act-bias) → passive→decisive.

    python optimistic_ctrl.py
"""
from __future__ import annotations
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_P2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2")
sys.path.insert(0, _P2)
from sim.combat import CombatCore, CombatConfig
from sim.core import NOOP, FIRE, UP, DOWN, LEFT, RIGHT
TURN = 0.196


def _wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def optimistic_action(g, tau_fire, dodge=True):
    """closed-loop on OBSERVED state. tau_fire = permissive firing tolerance (the act-bias knob)."""
    err = _wrap(np.arctan2(g.ey - g.py, g.ex - g.px) - g.pth)         # observed aim error
    dist = np.hypot(g.ex - g.px, g.ey - g.py)
    # rough dodge: an enemy shell close + roughly heading at me → move (rough lookahead, not a precise intercept)
    if dodge:
        for s in g.shells:
            if s["owner"] == 1:
                d = np.hypot(s["x"] - g.px, s["y"] - g.py)
                heading_at_me = abs(_wrap(np.arctan2(g.py - s["y"], g.px - s["x"]) - np.arctan2(s["vy"], s["vx"])))
                if d < 30 and heading_at_me < 0.5:
                    return UP if abs(err) < np.pi / 2 else DOWN          # break the shell's line by translating
    if abs(err) > 0.6 * TURN:
        return RIGHT if err > 0 else LEFT                              # closed-loop aim
    if g.pcool <= 0 and abs(err) < tau_fire:
        return FIRE                                                   # act-biased: fire when ROUGHLY aligned
    if dist > 55:
        return UP                                                     # close the distance (facing the target)
    return NOOP


def play(seed, tau_fire, to=2, max_steps=600, dodge=True):
    g = CombatCore(CombatConfig(opp_fire_every=18, opp_fire_cone=0.25)); g.reset(seed)
    fires = 0
    for t in range(max_steps):
        a = optimistic_action(g, tau_fire, dodge); fires += int(a == FIRE)
        g.step(int(a))
        if max(g.score_me, g.score_opp) >= to:
            break
    return g.score_me, g.score_opp, fires, t + 1


def bench(tau_fire, n=24, base=70000, dodge=True):
    w = l = d = mh = gh = tf = ts = 0
    for ep in range(n):
        sm, so, fires, steps = play(base + ep, tau_fire, dodge=dodge)
        w += sm > so; l += so > sm; d += sm == so; mh += sm; gh += so; tf += fires; ts += steps
    hit_rate = 100 * mh / max(tf, 1)
    print(f"  τ_fire {np.degrees(tau_fire):4.0f}°{'  (no-dodge)' if not dodge else '':12s}: WON {w:2d}/{n}  LOST {l:2d}  DREW {d:2d}   "
          f"fires {100*tf/max(ts,1):.0f}%  got-hit {gh}  per-shot-hit {hit_rate:.0f}%")
    return w


def run():
    print("=" * 92); print("STAGE 1 — optimistic closed-loop act-biased controller (same imprecise setting as vmpc)"); print("-" * 92)
    print("  anchors: oracle_both 10/12 (ceiling) · vmpc 0/12 (pessimistic open-loop MPC) · random 2/12 (floor)")
    print("  τ_fire sweep (act-bias): strict→permissive, watch passive→decisive:")
    for tau in (0.06, 0.12, 0.25, 0.45):
        bench(tau)
    print("  ablation — drop the dodge (isolate aiming/firing):")
    bench(0.25, dodge=False)
    print("=" * 92)


if __name__ == "__main__":
    run()
