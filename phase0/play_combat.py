"""
PLAY COMBAT with the Phase-0 front-end (the precision wall is crossed — play_precision.py: player 5.5px / enemy
2.7px / heading 1.3° / 97% firing-ready). Online self-perceiving planner: every step it perceives player+enemy
positions and player heading FROM PIXELS (proposer→associator + M2 pose/region-grow), leads the slow shell, fires
when aligned, approaches/wedge-escapes. Identity: player seeded from spawn side (you know where you start) then
LOCKED by efference (I know my own actions → predict my next pose → match my slot); enemy = the other tank track.
Outcome (hits/wins) read from the sim's score_me/score_opp (fair ground truth for planner AND baseline).

Compares LEAD planner (predict the target's motion) vs REACT baseline (aim straight at the enemy) — same perception.

    python play_combat.py
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_P1 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase1")
_P2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2")
sys.path.insert(0, _P1); sys.path.insert(0, _P2)
from sim import Renderer
from sim.combat import CombatCore, CombatConfig
from sim.core import NOOP, FIRE, UP, DOWN, LEFT, RIGHT
from softcolor import render_soft
from proposer import Proposer
from associator import Associator
from train_proposer import _chan
from foveal import FovealPose
from gate1 import dev
W, H = 200.0, 240.0; HIRES = 168; HERE = os.path.dirname(os.path.abspath(__file__))
POSE = FovealPose(R=16.0, res=HIRES)
SHELL_SPEED, TANK_SPEED, SHELL_LIFE, TURN = 3.0, 2.0, 70, 0.196


def _load():
    prop = Proposer(K=8, C=128, in_ch=4).to(dev); prop.load_state_dict(torch.load(HERE + "/proposer.pt", map_location=dev)["model"]); prop.eval()
    assoc = Associator(K=8, e_dim=16).to(dev); assoc.load_state_dict(torch.load(HERE + "/associator.pt", map_location=dev)["model"]); assoc.eval()
    return prop, assoc


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def decide(pp, ph, ep, ev, pcool, mode, blocked):
    """player pos/heading, enemy pos/vel, fire-cooldown, mode(lead/react), blocked → action."""
    to = ep - pp; dist = np.hypot(*to)
    lead_t = min(dist / SHELL_SPEED, SHELL_LIFE) if mode == "lead" else 0.0
    aim = ep + ev * lead_t
    err = _wrap(np.arctan2(aim[1] - pp[1], aim[0] - pp[0]) - ph)
    if blocked and abs(err) < 0.6 * TURN:                              # wedged but facing target → sidestep by turning
        return LEFT
    if abs(err) > 0.6 * TURN:
        return RIGHT if err > 0 else LEFT
    if pcool <= 0 and dist < SHELL_SPEED * SHELL_LIFE:
        return FIRE
    if dist > 45:
        return UP                                                      # close the distance (facing the target)
    return NOOP


@torch.no_grad()
def _perceive(prop, assoc, state, g):
    rgb = render_soft(g, Renderer); ch, state["L"] = _chan(rgb, state["L"])
    grayhi = Renderer(g, HIRES, HIRES, grayscale=True).render().astype(np.float32) / 255.0
    kp, pres, e, _ = prop.detect(torch.from_numpy(ch[None]).to(dev))
    if state["slots"] is None:
        state["slots"] = assoc.init_slots(kp, e)
    else:
        _, state["slots"] = assoc.step(state["slots"], kp, e, hard=True)
    posn = state["slots"]["pos"][0].cpu().numpy()                      # (K,2) [-1,1]
    spx = (posn + 1) / 2 * np.array([W, H]); presn = pres[0].cpu().numpy()
    return spx, posn, presn, grayhi


def _refine(grayhi, posn_k):
    o, valid, ctr = POSE.read(grayhi, posn_k[None])
    px = (ctr[0] + 1) / 2 * np.array([W, H])
    head = np.arctan2(o[0, 1], o[0, 0]) if valid[0] else None
    return px, head, valid[0]


@torch.no_grad()
def play(prop, assoc, seed, mode, T=300):
    g = CombatCore(CombatConfig(opp_fire_every=18, opp_fire_cone=0.25)); g.reset(seed)
    state = {"L": None, "slots": None}
    pp = ep = None; ph = 0.0; evel = np.zeros(2); last_a = NOOP; prev_pp = None
    for t in range(T):
        spx, posn, presn, grayhi = _perceive(prop, assoc, state, g)
        cand = [k for k in range(len(spx)) if presn[k] > 0.4]
        if not cand:
            g.step(NOOP); continue
        if pp is None:                                                 # bootstrap: leftmost high-π = player (spawn side)
            cs = sorted(cand, key=lambda k: spx[k, 0])
            pk = cs[0]; ek = cs[-1] if len(cs) > 1 else cs[0]
            pp, _h, _ = _refine(grayhi, posn[pk]); ep, _, _ = _refine(grayhi, posn[ek])
            ph = _h if _h is not None else 0.0
        else:
            ppred = pp + (TANK_SPEED * np.array([np.cos(ph), np.sin(ph)]) if last_a == UP else 0.0)
            pk = min(cand, key=lambda k: np.hypot(*(spx[k] - ppred)))
            npp, nph, ok = _refine(grayhi, posn[pk])
            prev_pp = pp; pp = npp if np.hypot(*(npp - ppred)) < 25 else ppred
            if last_a in (LEFT, RIGHT, UP) and nph is not None:
                ph = nph
            ek = min([k for k in cand if k != pk] or [pk], key=lambda k: np.hypot(*(spx[k] - ep)))
            nep, _, _ = _refine(grayhi, posn[ek]); nep = nep if np.hypot(*(nep - ep)) < 40 else spx[ek]
            evel = 0.5 * evel + 0.5 * (nep - ep); ep = nep
        blocked = prev_pp is not None and last_a == UP and np.hypot(*(pp - prev_pp)) < 0.5
        a = decide(pp, ph, ep, evel, g.pcool, mode, blocked)
        g.step(int(a)); last_a = a
    return g.score_me, g.score_opp


def run(n_games=24, base=90000, T=300):
    prop, assoc = _load()
    res = {}
    for mode in ("lead", "react"):
        hits = got = wins = 0
        for ep in range(n_games):
            sm, so = play(prop, assoc, base + ep, mode, T)
            hits += sm; got += so; wins += int(sm > so)
        res[mode] = (hits, got, wins)
    print("=" * 78); print(f"PLAY COMBAT — Phase-0 front-end online planner ({n_games} games, {T} steps)"); print("-" * 78)
    for mode in ("lead", "react"):
        h, gt, w = res[mode]
        print(f"  {mode.upper():6s}:  my hits {h:3d}   got hit {gt:3d}   WON {w}/{n_games}")
    print("-" * 78)
    print(f"  (reference: geometric planner on TRUE positions won 8/24; latent planner NEVER fired)")
    print("=" * 78)


if __name__ == "__main__":
    run()
