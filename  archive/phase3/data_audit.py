"""
Step 0.5 / GATE 0 — data audit (the pre-registered ABORT condition). For Pong and Combat: define the terminal
win/loss label Y, generate episodes under a competent policy, and report win/loss BALANCE + game-CLOSENESS. If the
data is ~all-wins/all-losses or has few genuinely-close games, V collapses to the base-rate constant and swings
vanish → rebalance BEFORE building V. Uses fast TRUE-STATE policies (the audit needs only outcome distributions).

    python data_audit.py
"""
from __future__ import annotations
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_P2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2")
sys.path.insert(0, _P2)
from sim import PongCore, PongConfig
from sim.combat import CombatCore, CombatConfig
from sim.core import NOOP, FIRE, UP, DOWN, LEFT, RIGHT
TURN = 0.196


# BALANCED settings locked by Gate-0 sweep (data_audit sweep): both games ~48–55% win-rate, decisive, scoring.
PONG_CFG = dict(ball_speed=4.8, paddle_h=18.0)        # faster ball + smaller paddle ⇒ both miss ⇒ points scored
PONG_NOISE = 0.30
COMBAT_AIM_NOISE = 0.60


def pong_episode(seed, to=3, max_steps=2500, noise=PONG_NOISE):
    g = PongCore(PongConfig(**PONG_CFG)); g.reset(seed); rng = np.random.default_rng(seed)
    traj = []
    for t in range(max_steps):
        a = (UP if g.by < g.my_y else DOWN) if rng.random() > noise else int(rng.choice([NOOP, UP, DOWN]))
        info, r, done = g.step(a)
        traj.append((g.score_me, g.score_opp))
        if done or max(g.score_me, g.score_opp) >= to:
            break
    return traj, g.score_me, g.score_opp


def combat_episode(seed, to=2, max_steps=600, aim_noise=COMBAT_AIM_NOISE):
    g = CombatCore(CombatConfig(opp_fire_every=18, opp_fire_cone=0.25)); g.reset(seed); rng = np.random.default_rng(seed)
    traj = []; blocked = False; prev = (g.px, g.py)
    for t in range(max_steps):
        err = (np.arctan2(g.ey - g.py, g.ex - g.px) - g.pth + np.pi) % (2 * np.pi) - np.pi + rng.normal(0, aim_noise)
        if blocked and abs(err) < 0.6 * TURN:
            a = LEFT
        elif abs(err) > 0.6 * TURN:
            a = RIGHT if err > 0 else LEFT
        elif g.pcool <= 0:
            a = FIRE
        elif np.hypot(g.ex - g.px, g.ey - g.py) > 45:
            a = UP
        else:
            a = NOOP
        info, r, done = g.step(int(a))
        blocked = (a == UP and (g.px, g.py) == prev); prev = (g.px, g.py)
        traj.append((g.score_me, g.score_opp))
        if done or max(g.score_me, g.score_opp) >= to:
            break
    return traj, g.score_me, g.score_opp


def audit(name, epfn, n=120, base=0):
    Y = []; margins = []; leadchg = []; lens = []; tot_me = tot_op = 0
    for ep in range(n):
        traj, sm, so = epfn(base + ep)
        if sm == so:
            y = -1                                                     # draw
        else:
            y = int(sm > so)
        Y.append(y); margins.append(abs(sm - so)); lens.append(len(traj)); tot_me += sm; tot_op += so
        diff = np.array([a - b for a, b in traj]); sign = np.sign(diff); sign = sign[sign != 0]
        leadchg.append(int(np.sum(np.abs(np.diff(sign)) > 0)) if len(sign) > 1 else 0)
    Y = np.array(Y); dec = Y[Y >= 0]
    print(f"\n=== {name} ({n} episodes) ===")
    print(f"  decisive games: {len(dec)}/{n}  ({100*len(dec)/n:.0f}%)   draws: {int((Y<0).sum())}")
    if len(dec):
        print(f"  player WIN-RATE among decisive: {100*dec.mean():.0f}%   (balance target ~40–60%)")
    print(f"  final margin: mean {np.mean(margins):.2f}  | close (margin≤1): {100*np.mean(np.array(margins)<=1):.0f}%")
    print(f"  games with ≥1 LEAD CHANGE: {100*np.mean(np.array(leadchg)>0):.0f}%  (mean {np.mean(leadchg):.1f})")
    print(f"  scoring: {tot_me/n:.1f} me / {tot_op/n:.1f} opp per game | mean length {np.mean(lens):.0f} steps")
    balanced = len(dec) >= 0.5 * n and 0.30 <= dec.mean() <= 0.70 and np.mean(np.array(margins) <= 1) > 0.2
    print(f"  → GATE 0 {'PASS (balanced + close enough)' if balanced else 'CONCERN (rebalance before V)'}")
    return balanced


if __name__ == "__main__":
    print("GATE 0 — data audit (balance + closeness; abort if degenerate)")
    audit("PONG  (first-to-5, ball-tracker vs built-in opp)", pong_episode)
    audit("COMBAT (first-to-3 hits, aim vs engaged opp)", combat_episode)
