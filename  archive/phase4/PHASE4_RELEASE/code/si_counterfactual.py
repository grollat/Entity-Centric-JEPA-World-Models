"""
PHASE 4 — GATE 1 (idea-check): per-entity COUNTERFACTUAL short-horizon REWARD saliency selects the threat.

The prior negative: long-horizon win-prob V has no per-entity threat saliency (attention 1%, with 3 lives no single
bomb is win-decisive). The fix (spec): objective = per-entity counterfactual SHORT-HORIZON reward —
    sal(e) = R(act on e) − R(ignore e)
on the game's INTERMEDIATE reward (score − life·penalty, denser than terminal), rolled k frames, with the IGNORE
path = passive default (so e's consequence shows; rolling the reward-OPTIMAL policy makes saliency vanish). Isolate
e by removing the other competing entities + disabling new spawns in the rollout; "act on e" = the best of a small
action set (reward decides — NOT a geometric dodge rule). Threats are conservative (a life ≫ a point).

CHEAPEST-FIRST idea-check: validate the FORMULATION with a true-sim rollout (deepcopy) — if it can't rank the threat
even with the true sim, the perception-only world-model version won't either. PASS ⇒ build the perceived-rollout
version next. Reference: surprise-alone selects the bomb 49% / value-attention 1% / geometric ~100%.

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/si_counterfactual.py
"""
from __future__ import annotations
import os, sys, copy
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import GAMES
from sim.core import NOOP, FIRE, LEFT, RIGHT
import si_control as ctrl

K = 44; LIFE_PEN = 8.0                                          # horizon ≈ a bomb's fall time; a life ≈ 8 points
ACT_SET = [[LEFT] * K, [RIGHT] * K, [FIRE] + [NOOP] * (K - 1),
           [LEFT] * 8 + [FIRE] + [NOOP] * (K - 9), [RIGHT] * 8 + [FIRE] + [NOOP] * (K - 9)]


def _reward(g0, acts):
    """roll a COPY of the sim under an action sequence; intermediate reward = Δscore − penalty·Δlives_lost."""
    g = copy.deepcopy(g0); g.cfg = copy.copy(g.cfg); g.cfg.bomb_every = 10 ** 9   # no NEW spawns during the rollout
    s0, l0 = g.score_me, g.lives
    for a in acts:
        if g.done:
            break
        g.step(int(a))
    return (g.score_me - s0) - LIFE_PEN * (l0 - g.lives)


def _isolate(g0, keep_bomb=None, keep_alien=None):
    """a COPY with only entity e present (others removed) so act-vs-ignore reveals e's marginal reward impact."""
    g = copy.deepcopy(g0)
    if keep_bomb is not None:
        g.bombs = [list(keep_bomb)]
    else:
        g.bombs = []
    if keep_alien is not None:
        al = np.zeros_like(g.alive); al[keep_alien] = True; g.alive = al          # keep one alien (a target)
    return g


def saliency(g0, e):
    """sal(e) = max_act R(act) − R(ignore=NOOP), on the e-isolated scene. Conservative (a missed threat is costly)."""
    ge = _isolate(g0, keep_bomb=e["bomb"], keep_alien=e["alien"])
    r_ignore = _reward(ge, [NOOP] * K)
    r_act = max(_reward(ge, a) for a in ACT_SET)
    return r_act - r_ignore


def candidates(g):
    """perceived-agnostic candidate list for the idea-check: each live bomb + a sample of front aliens."""
    cs = []
    for b in g.bombs:
        cs.append(dict(kind="bomb", bomb=tuple(b), alien=None, xy=(b[0] / g.width * 84, b[1] / g.height * 84)))
    alive = np.argwhere(g.alive)
    front = sorted(alive, key=lambda rc: -g._axy(rc[0], rc[1])[1])[:4]
    for rc in front:
        x, y = g._axy(rc[0], rc[1]); cs.append(dict(kind="alien", bomb=None, alien=tuple(rc),
                                                    xy=(x / g.width * 84, y / g.height * 84)))
    return cs


def lethal_bomb(g):
    """ground-truth threat (EVAL only): the bomb that hits the ship under passive play (no new spawns)."""
    g2 = copy.deepcopy(g); g2.cfg = copy.copy(g2.cfg); g2.cfg.bomb_every = 10 ** 9
    pre = {id(b): tuple(b) for b in g2.bombs}
    for _ in range(K):
        if g2.done:
            break
        info, _, _ = g2.step(NOOP)
        if "player_hit" in info["events"]:
            gone = [bid for bid in pre if all(id(b) != bid for b in g2.bombs)]
            return pre[gone[0]] if gone else None
    return None


def run(n_eps=20):
    top_is_threat = tot = 0; bomb_sal_rank = []
    for ep in range(n_eps):
        g = GAMES["space_invaders"](); g.reset(ep); rng = np.random.default_rng(ep)
        for t in range(2400):
            if g.bombs:
                lb = lethal_bomb(g)                             # a real passive-lethal threat exists this frame?
                if lb is not None:
                    cs = candidates(g); sals = np.array([saliency(g, e) for e in cs])
                    top = int(np.argmax(sals)); tx, ty = cs[top]["xy"]
                    lbx, lby = lb[0] / g.width * 84, lb[1] / g.height * 84
                    tot += 1; top_is_threat += int(np.hypot(tx - lbx, ty - lby) < 8 and cs[top]["kind"] == "bomb")
            # data policy: NON-dodging (aim/shoot only) so the ship is genuinely EXPOSED to threats
            g.step(int(ctrl.optimistic_action(g, dodge=False)))
            if g.done:
                break
        if tot >= 150:
            break
    print(f"\n=== GATE 1 (idea-check): counterfactual-reward saliency  ({tot} threat-frames) ===")
    print(f"top-saliency entity IS the lethal threat: {100*top_is_threat/max(tot,1):.0f}%   "
          f"(reference: surprise 49% / value-attention 1% / geometric ~100%)")
    print("PASS ⇒ the counterfactual-reward FORMULATION ranks the threat → build the perceived-rollout version.")


if __name__ == "__main__":
    run()
