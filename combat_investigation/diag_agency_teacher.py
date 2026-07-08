"""
D2b (effector agency: action→Δpos vs action→Δheading) + D2c (heading reliability) + D3 (teacher competence).
Non-invasive; scored against eval-only groundtruth. No edits to shared code.
"""
from __future__ import annotations
import os, sys, math
import numpy as np
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, "phase0"), os.path.join(_ROOT, "phase1"), os.path.join(_ROOT, "phase2"),
           os.path.join(_ROOT, "phase4"), os.path.join(_ROOT, "full_architecture")):
    sys.path.insert(0, _p)
import config as C
import perception as P
import perceived_controller as PC
from perceived_state import _heading, _effector_channel
from simulator import GAMES, Renderer
from simulator.core import NOOP, FIRE, DOWN, UP, LEFT, RIGHT
from softcolor import render_soft
from train_proposer import _chan

dev = PC.dev; ACTS = PC.NR.ADAPT["combat"]["acts"]


def _r2(oh, y):
    """explained variance of y (n,d) from one-hot actions oh (n,a)."""
    oh = oh - oh.mean(0, keepdims=True); y = y - y.mean(0, keepdims=True); tot = (y ** 2).sum() + 1e-9
    coef, *_ = np.linalg.lstsq(oh, y, rcond=None)
    return float(1.0 - ((y - oh @ coef) ** 2).sum() / tot)


def d2bc(n_eps=8, base=6000):
    dpos_r2, dhead_r2, head_nz, head_err = [], [], [], []
    for ep in range(n_eps):
        g = GAMES["combat"](); g.reset(base + ep); rng = np.random.default_rng(base + ep); info = g.info()
        EX, EY, TH, AC, PH, Lst = [], [], [], [], [], []; Lprev = None
        for t in range(500):
            m1, Lprev = _chan(render_soft(g, Renderer), Lprev)
            EX.append(g.px); EY.append(g.py); TH.append(g.pth)                 # true effector pos + heading (eval-only)
            ph = _heading(m1[0], g.px / g.width * 84, g.py / g.height * 84)     # perceived heading at TRUE effector px
            PH.append(ph)
            a = int(rng.choice(ACTS)); AC.append(a); info, _, done = g.step(a)
            if done:
                break
        n = len(AC); oh = np.eye(6, dtype=np.float32)[np.array(AC)]
        pos = np.stack([np.diff(EX), np.diff(EY)], -1)                          # Δposition
        head = np.array([((TH[i + 1] - TH[i] + math.pi) % (2 * math.pi) - math.pi) for i in range(n - 1)])[:, None]  # Δheading
        dpos_r2.append(_r2(oh[:n - 1], pos)); dhead_r2.append(_r2(oh[:n - 1], head))
        th = np.array(TH); ph = np.array(PH)
        head_nz.append(float(np.mean(np.abs(ph) > 1e-6)))
        m = np.abs(ph) > 1e-6
        if m.any():
            err = np.abs((ph[m] - th[m] + math.pi) % (2 * math.pi) - math.pi)
            head_err.append(float(np.degrees(np.mean(err))))
    return (float(np.mean(dpos_r2)), float(np.mean(dhead_r2)), float(np.mean(head_nz)),
            float(np.mean(head_err)) if head_err else float("nan"))


def _named(info, nm): return next((e for e in info["entities"] if e.name == nm), None)


def approach_heur(g, info, rng):
    """combat_heur + APPROACH: drive UP (forward) when the opponent is far AND roughly aimed. Uses a MEASURED scale
    (3× tank size), not a tuned constant. Shells are ranged but a moving target is easier hit up close."""
    t = _named(info, "tank"); o = _named(info, "opponent")
    if t is None or o is None:
        return int(rng.choice([FIRE, UP]))
    want = math.atan2(o.y - t.y, o.x - t.x); d = (want - g.pth + math.pi) % (2 * math.pi) - math.pi
    dist = math.hypot(o.x - t.x, o.y - t.y)
    if abs(d) > 0.35:
        return LEFT if d < 0 else RIGHT
    if dist > 3 * g.cfg.tank:
        return UP
    return FIRE


def teacher_stats(heur, name, n_eps=50, base=7000):
    from collections import Counter
    wins = 0; acts = []
    for ep in range(n_eps):
        g = GAMES["combat"](); g.reset(base + ep); info = g.info(); rng = np.random.default_rng(ep)
        for t in range(1200):
            a = heur(g, info, rng); acts.append(int(a)); info, _, done = g.step(int(a))
            if done:
                break
        wins += info["score"] > 0
    nm = {NOOP: "NOOP", FIRE: "FIRE", UP: "UP", DOWN: "DOWN", LEFT: "LEFT", RIGHT: "RIGHT"}
    c = Counter(acts); tot = len(acts)
    mix = ", ".join(f"{nm[k]}:{100*v/tot:.0f}%" for k, v in sorted(c.items()))
    return f"{name}: win {100*wins/n_eps:.0f}% ({wins}/{n_eps}) | mix {{{mix}}}"


def main():
    dp, dh, nz, he = d2bc()
    t_old = teacher_stats(PC.NR.ADAPT["combat"]["heur"], "combat_heur (current)")
    t_new = teacher_stats(approach_heur, "approach-augmented")
    L = ["# COMBAT D2b/D2c/D3 — agency, heading, teacher (measured)", "",
         "## D2b — effector agency: is the action's effect on POSITION or HEADING?",
         f"- R²(action → Δposition) = **{dp:.2f}**   ·   R²(action → Δheading) = **{dh:.2f}**   → "
         f"{'agency is HEADING-dominant (the Δpos agency rule is blind to a rotation-effector)' if dh > dp + 0.1 else 'agency is position-dominant (rule ok)'}",
         "## D2c — perceived heading reliability (at the TRUE effector)",
         f"- `_heading` non-zero on **{100*nz:.0f}%** of frames · mean angular error when non-zero **{he:.0f}°**",
         "## D3 — teacher competence (50 eps each)",
         f"- {t_old}", f"- {t_new}",
         "  (AWR can only imitate what the teacher demonstrates; if the current teacher never drives (UP=0%), the policy can't learn to approach.)"]
    rep = "\n".join(L); print("\n" + rep)
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "D2bc_D3.md"), "w").write(rep + "\n")


if __name__ == "__main__":
    main()
