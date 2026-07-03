"""
PHASE 4 — GATE 3.5: ONE reconciled priority rule, NO hand constants, emergent transient.

The multiplicative(GATE2)-vs-additive(GATE3) dispute dissolves by REGIME-SWITCHING on whether a candidate is BOUND:
  • UNBOUND candidate (no slot yet) → cannot roll a counterfactual (no slot) → only signal is SURPRISE ε →
    drives ORIENTING/recruitment.
  • BOUND candidate (has a slot) → priority = counterfactual SALIENCY → drives SELECTION.
Cross-regime comparison is resolved NOT by scaling units but by a one-fixation ORIENTING BUDGET: if a NEW surprise
peak exceeds the measured ε noise-floor, orient to it (and bind); else foveate the max-saliency bound slot.

The transient/decay/IOR are EMERGENT, not parameters: foveating an unbound entity BINDS it → it is now explained →
its ε DROPS next frame (the predictive loop) → it leaves the orienting regime; if its saliency≈0 it simply has low
priority and attention returns to the high-saliency threat. Capture-then-return for free — no GAIN, no IOR, no decay.

NO-HAND-CONSTANT rule: ε-gate = measured ε noise-floor over EXPLAINED (bound) regions; σ = measured readout decode
error; LIFE_PEN = measured expected score-per-life; horizon = measured bomb-traverse time.

This file measures the constants + demonstrates the EMERGENT ε-drop after binding (the core that replaces the
hand-tuned decay/IOR). Full per-stage re-validation of GATE 2 + 3 under this rule is the next step.

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/si_gate35.py
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import GAMES, Renderer
from sim.core import NOOP, LEFT, RIGHT
import si_world as w
import si_world_eval as wev
import si_control as ctrl
import si_cf_perceived as CF
import si_recruit as Rc

dev = wev.dev


# ---- measured constants (replace the hand numbers) ----
@torch.no_grad()
def measure_sigma(m, R, n=12, base=41000):
    """σ = the readout's own decode error → 'near' means within the model's measured uncertainty (not a literal 7px)."""
    err = []
    for ep in range(n):
        f, pos, pres, a = w.episode(base + ep)
        if len(f) < w.STACK + 2:
            continue
        Z = wev._bind_episode(m, f, pos, pres); px = wev._px(pos)
        for t in range(w.STACK, len(f)):
            for s in range(w.NS):
                if pres[t][s]:
                    p = R.predict(Z[t][s][None])[0]; err.append(np.hypot(p[0] - px[t][s, 0], p[1] - px[t][s, 1]))
    return float(np.median(err))


def measure_eps_floor(n=8, base=42000):
    """ε noise-floor = ε over EXPLAINED (bound-slot) regions → an unbound peak must exceed what 'explained' produces."""
    vals = []
    for ep in range(n):
        g = GAMES["space_invaders"](); g.reset(base + ep); grays = []
        for t in range(300):
            grays.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0)
            if len(grays) > w.STACK:
                fpos, fpres = w._slots(g)
                em = Rc.surprise_map(CF._stack(grays, len(grays) - 1), fpos, fpres)
                for s in range(w.NS):                       # sample ε AT the bound slots (explained regions)
                    if fpres[s]:
                        cx = int((fpos[s, 0] + 1) / 2 * 84); cy = int((fpos[s, 1] + 1) / 2 * 84)
                        vals.append(em[max(0, cy - 1):cy + 2, max(0, cx - 1):cx + 2].max())
            g.step(int(ctrl.optimistic_action(g)))
            if g.done:
                break
    return float(np.percentile(vals, 95))


def measure_life_value():
    """LIFE_PEN = score a life enables = total clearable score / number of lives (reward-derived from the score
    structure — permitted game-specific). A life ≈ 1/n_lives of the game, NOT the full score."""
    c = GAMES["space_invaders"]().cfg
    return float((c.rows * c.cols) / c.lives)


def measure_horizon(n=10, base=44000):
    """rollout horizon = measured median bomb LIFETIME (first-seen → removed: hits ship/shield/floor) ≈ fall time."""
    times = []
    for ep in range(n):
        g = GAMES["space_invaders"](); g.reset(base + ep); seen = {}
        for t in range(2400):
            ids = set(id(b) for b in g.bombs)
            for b in g.bombs:
                seen.setdefault(id(b), t)
            for bid in list(seen):
                if bid not in ids:                          # bomb just removed → its lifetime
                    times.append(t - seen[bid]); del seen[bid]
            g.step(int(ctrl.optimistic_action(g, dodge=False)))
            if g.done:
                break
    return int(np.median(times)) if times else 44


def _pos2(ship, bomb):
    pos = np.zeros((w.NS, 2), np.float32); pres = np.zeros(w.NS, np.float32)
    pos[0] = [ship[0] / 84 * 2 - 1, ship[1] / 84 * 2 - 1]; pres[0] = 1.0
    pos[1] = [bomb[0] / 84 * 2 - 1, bomb[1] / 84 * 2 - 1]; pres[1] = 1.0
    return pos, pres


@torch.no_grad()
def predictive_eps_drop(m, R, K, n_eps=30, n=120):
    """PREDICTIVE ε over a K-STRIDE horizon: ε(UNBOUND) = the entity's full observed displacement over K·S frames
    (no model predicts it); ε(BOUND) = the residual after rolling the world-model predictor K steps from {ship,bomb}.
    Over a longer horizon the accumulated motion exceeds the model's per-step noise, so a directionally-correct
    rollout yields a genuine drop — governed by PREDICTION quality, not a mask. Sweep K to find the regime."""
    eub, ebd = [], []; S = w.STRIDE
    for ep in range(n_eps):
        g = GAMES["space_invaders"](); g.reset(ep); grays = []; traj = []
        for t in range(2400):
            grays.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0)
            traj.append(dict(bombs={id(b): (b[0] / g.width * 84, b[1] / g.height * 84) for b in g.bombs},
                             ship=(g.px / g.width * 84, g.cfg.ship_y / g.height * 84)))
            g.step(int(ctrl.optimistic_action(g)))
            if g.done:
                break
        for t in range(w.STACK + S, len(grays) - K * S):
            for bid, (bx, by) in traj[t]["bombs"].items():
                tf = t + K * S
                if not (20 < by < 50 and bid in traj[t - S]["bombs"] and bid in traj[tf]["bombs"]):
                    continue
                bxp, byp = traj[t - S]["bombs"][bid]; bxn, byn = traj[tf]["bombs"][bid]
                p0, pres = _pos2(traj[t - S]["ship"], (bxp, byp)); p1, _ = _pos2(traj[t]["ship"], (bx, by))
                z0 = CF._bind(m, CF._stack(grays, t - S), p0, pres); z1 = CF._bind(m, CF._stack(grays, t), p1, pres)
                prm = torch.from_numpy(pres[None]).float().to(dev); win = [z0, z1]
                for _ in range(K):
                    zhat = win[-1] + m.predictor(torch.stack(win, 1), torch.tensor([0]).to(dev), present=prm)[0]
                    win = [win[1], zhat]
                pred = R.predict(win[-1][0].cpu().numpy())[1]   # K-step world-model-predicted bomb position
                eub.append(float(np.hypot(bxn - bx, byn - by)))             # ε unbound = full K-step motion
                ebd.append(float(np.hypot(bxn - pred[0], byn - pred[1])))   # ε bound = K-step prediction residual
            if len(eub) >= n:
                break
        if len(eub) >= n:
            break
    return np.array(eub), np.array(ebd)


def _at(em, x, y, r=3):
    x0, y0 = max(0, int(x - r)), max(0, int(y - r))
    win = em[y0:int(y + r), x0:int(x + r)]
    return float(win.max()) if win.size else 0.0


def run():
    m = wev._load(); R = CF.fit_readout(m)
    sigma = measure_sigma(m, R); floor = measure_eps_floor(); life = measure_life_value(); hor = measure_horizon()
    print("\n=== GATE 3.5 — measured constants (no hand numbers) ===")
    print(f"  σ (readout decode error)      = {sigma:.1f}px   (was hand-set 7)")
    print(f"  ε noise-floor (explained 95p) = {floor:.3f}     (was hand-set 0.05)")
    print(f"  LIFE_PEN (score per life)     = {life:.1f}      (was hand-set 8)")
    print(f"  horizon (bomb traverse, med)  = {hor} frames    (was hand-set ~44)")
    print("  (transferability caveat: σ measured vs true positions, LIFE/horizon from sim structure/labels — keep,"
          " but re-ground from the model's own uncertainty / V-drop / reward-event latency for Mario.)")
    print("\n=== GENUINE emergent transient: PREDICTIVE ε (observed motion − model-predicted motion), HORIZON SWEEP ===")
    print(f"  {'K·stride':>10} {'ε_unbound':>10} {'ε_bound':>9} {'drop':>6}   (drop>0 ⇒ model predicts better than no-motion)")
    for K in (1, 2, 4, 6, 8):
        eub, ebd = predictive_eps_drop(m, R, K)
        if not len(eub):
            continue
        u, b = np.median(eub), np.median(ebd)
        print(f"  {K*w.STRIDE:>8}f  {u:>8.2f}px {b:>7.2f}px {100*(1-b/max(u,1e-6)):>5.0f}%")
    print("  ⇒ predictive ε drops only where the world model PREDICTS the trajectory (no mask). If it never drops,")
    print("    the world-model rollout precision is the bottleneck — an honest RED for the emergent transient.")


if __name__ == "__main__":
    run()
