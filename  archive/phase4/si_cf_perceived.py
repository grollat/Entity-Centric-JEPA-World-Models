"""
PHASE 4 — GATE 1 perceived sub-gate: counterfactual-reward saliency via the WORLD MODEL (no true-sim rollout, no
true reward). Removes the idea-check's two scaffolds:
  • rollout engine: true-sim deepcopy → roll the si_world PREDICTOR on bound slots, decode positions with the readout;
  • reward: true score/lives → a SOFT COLLISION on decoded positions (an almost-hit still drops reward, so the
    precision cap is OK by design — occurrents validate by rollout, not single-frame decode).
sal(e) = max_act R(act) − R(NOOP) on the {ship, e}-ISOLATED scene (present-mask zeros every slot but ship + e; the
model's learned e_∅ handles absent). Reward R(act) = −LIFE_PEN·exp(−d_min²/2σ²), d_min = closest ship↔e over the roll.
Under NOOP a real threat's d_min is small (penalty); under LEFT/RIGHT the ship slides away (d_min grows) → high sal.

Variant A = ORACLE seed (role positions) — isolates the world-model-rollout variable. Variant B = PERCEIVED seed
(proposer detections) — the full perception-only path. A≈79 & B≪A ⇒ binding/perception is the gap; A≪79 ⇒ rollout is.
PASS: clear the surprise baseline (49%) and degrade gracefully toward the true-sim 79% (don't demand 79% exactly).

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/si_cf_perceived.py
"""
from __future__ import annotations
import os, sys, copy
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import GAMES, Renderer
from sim.core import NOOP, LEFT, RIGHT
import si_world as w
import si_world_eval as wev
import si_control as ctrl
import si_counterfactual as cf
import si_perceived_value as P

dev = wev.dev
ROLLK = 12; LIFE_PEN = 8.0; SIGMA = 7.0                         # ~36-frame horizon; soft-collision width (84-px)
SHIP = 0


def _stack(grays, t):
    return np.stack([grays[max(0, t - (w.STACK - 1 - k) * w.STRIDE)] for k in range(w.STACK)])


def fit_readout(m, n=16, base=40000):
    from sklearn.linear_model import Ridge
    Xs, Ys = [], []
    for ep in range(n):
        f, pos, pres, a = w.episode(base + ep)
        if len(f) < w.STACK + 2:
            continue
        Z = wev._bind_episode(m, f, pos, pres); px = wev._px(pos)
        for t in range(w.STACK, len(f)):
            for s in range(w.NS):
                if pres[t][s]:
                    Xs.append(Z[t][s]); Ys.append(px[t][s])
    return Ridge(10.0).fit(np.array(Xs), np.array(Ys))


@torch.no_grad()
def _bind(m, stk, pos, pres):
    return m.bind_cond(torch.from_numpy(stk[None]).float().to(dev), torch.from_numpy(pos[None]).float().to(dev),
                       present=torch.from_numpy(pres[None]).float().to(dev))     # (1, NS, d)


@torch.no_grad()
def roll_dmin(m, R, grays, t, pos, pres, e_slot, action):
    """roll the predictor ROLLK stride-steps under `action`; return min decoded ship↔e distance (84-px)."""
    z0 = _bind(m, _stack(grays, t - w.STRIDE) if t - w.STRIDE >= 0 else _stack(grays, t), pos, pres)
    z1 = _bind(m, _stack(grays, t), pos, pres)
    prm = torch.from_numpy(pres[None]).float().to(dev); win = [z0, z1]; dmin = 1e9
    for k in range(ROLLK):
        a = torch.tensor([int(action)]).to(dev)
        zhat = win[-1] + m.predictor(torch.stack(win, 1), a, present=prm)[0]     # (1,NS,d)
        win = [win[1], zhat]
        p = R.predict(zhat[0].cpu().numpy())                   # (NS,2) decoded px
        dmin = min(dmin, float(np.hypot(p[SHIP, 0] - p[e_slot, 0], p[SHIP, 1] - p[e_slot, 1])))
    return dmin


def saliency(m, R, grays, t, pos, pres, e_slot):
    def rew(action):
        return -LIFE_PEN * np.exp(-roll_dmin(m, R, grays, t, pos, pres, e_slot, action) ** 2 / (2 * SIGMA ** 2))
    r_ignore = rew(NOOP)
    r_act = max(rew(LEFT), rew(RIGHT))
    return r_act - r_ignore


def _exy(g, e, kind):
    return (e[0], e[1]) if kind == "bomb" else g._axy(*e)        # entity (x,y) in sim units


def _seed_oracle(g, e, kind):
    """variant A — ORACLE seed: ship + e at their true role positions (isolates the world-model-rollout variable)."""
    pos, _ = w._slots(g); pos = pos.copy(); pres = np.zeros(w.NS, np.float32); pres[SHIP] = 1.0
    e_slot = 1 if kind == "bomb" else 3; ex, ey = _exy(g, e, kind)
    pos[e_slot] = [ex / g.width * 2 - 1, ey / g.height * 2 - 1]; pres[e_slot] = 1.0
    return pos, pres, e_slot


def _seed_perceived(g, e, kind, dets_px, dets_pr, ship_px):
    """variant B — PERCEIVED seed: ship + e seeded from the PROPOSER's nearest detection (jittery, may miss). Match
    is eval-only (which detection is e); the SEED is the detection's perceived position. None ⇒ not perceived."""
    if ship_px is None:
        return None
    ex, ey = _exy(g, e, kind); exh, eyh = ex / g.width * 84, ey / g.height * 84
    d = np.hypot(dets_px[:, 0] - exh, dets_px[:, 1] - eyh) + (dets_pr < 0.3) * 999
    j = int(np.argmin(d))
    if d[j] > 8:                                                # proposer didn't detect this entity
        return None
    pos = np.zeros((w.NS, 2), np.float32); pres = np.zeros(w.NS, np.float32)
    pos[SHIP] = [ship_px[0] / 84 * 2 - 1, ship_px[1] / 84 * 2 - 1]; pres[SHIP] = 1.0
    e_slot = 1 if kind == "bomb" else 3
    pos[e_slot] = [dets_px[j, 0] / 84 * 2 - 1, dets_px[j, 1] / 84 * 2 - 1]; pres[e_slot] = 1.0
    return pos, pres, e_slot


def _top_is_threat(m, R, grays, ti, cs, seeds, lb, W, H):
    sal = []
    for e, sd in zip(cs, seeds):
        if sd is None:
            sal.append(-1e9); continue                          # entity not perceived → cannot be the fovea target
        pos, pres, es = sd; sal.append(saliency(m, R, grays, ti, pos, pres, es))
    top = int(np.argmax(sal)); tx, ty = cs[top]["xy"]
    return int(np.hypot(tx - lb[0] / W * 84, ty - lb[1] / H * 84) < 8 and cs[top]["kind"] == "bomb")


def run(n_eps=20):
    m = wev._load(); R = fit_readout(m); prop = P._proposer(); print("readout fit", flush=True)
    hitA = hitB = tot = 0
    for ep in range(n_eps):
        g = GAMES["space_invaders"](); g.reset(ep); grays = []; prev = None
        for t in range(2400):
            grays.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0)
            _, _, _, prev = P.perceive(g, prop, prev)            # proposer detections (perceived) for variant B
            if g.bombs and len(grays) > w.STACK:
                lb = cf.lethal_bomb(g)
                if lb is not None:
                    cs = cf.candidates(g); ti = len(grays) - 1
                    dets_px = (prev["kp"] + 1) / 2 * 84; dets_pr = prev["pres"]
                    sd = np.hypot(dets_px[:, 0] - g.px / g.width * 84, dets_px[:, 1] - g.cfg.ship_y / g.height * 84) + (dets_pr < 0.3) * 999
                    sj = int(np.argmin(sd)); ship_px = dets_px[sj] if sd[sj] < 12 else None    # perceived ship
                    A = [_seed_oracle(g, e["bomb"] if e["kind"] == "bomb" else e["alien"], e["kind"]) for e in cs]
                    B = [_seed_perceived(g, e["bomb"] if e["kind"] == "bomb" else e["alien"], e["kind"],
                                         dets_px, dets_pr, ship_px) for e in cs]
                    tot += 1
                    hitA += _top_is_threat(m, R, grays, ti, cs, A, lb, g.width, g.height)
                    hitB += _top_is_threat(m, R, grays, ti, cs, B, lb, g.width, g.height)
            g.step(int(ctrl.optimistic_action(g, dodge=False)))   # exposed ship
            if g.done:
                break
        if tot >= 120:
            break
    print(f"\n=== GATE 1 perceived counterfactual saliency  ({tot} threat-frames) ===")
    print(f"  variant A (ORACLE seed, world-model rollout): {100*hitA/max(tot,1):.0f}%")
    print(f"  variant B (PERCEIVED seed, proposer dets)   : {100*hitB/max(tot,1):.0f}%")
    print(f"  references: surprise 49% / value-attn 1% / true-sim idea 79% / geometric ~100%")
    print("PASS if both clear surprise (49%); A≈B ⇒ perception-only path intact, B≪A ⇒ binding/perception is the gap.")


if __name__ == "__main__":
    run()
