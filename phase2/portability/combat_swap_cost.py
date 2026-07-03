"""
Does identity-swap actually COST the world model? (the gate before any re-ID build). MEASURE ONLY.

Build-2 judged re-ID by accuracy (66% < 75% bar) — wrong objective. Predicting the scene needs each entity's
observable STATE, not its identity LABEL. The RelationalPredictor is attention-based (permutation-equivariant by
construction) and injects the action at ONE slot (`add[:, effector_slot]=a`) — so swapping the two tank labels
yields the SAME predicted scene, and the ONLY cost of a swap is ACTION-ROUTING (the action driving the wrong
tank). And since most Combat actions ROTATE in place, mis-routing them barely moves POSITION → the swap cost
should be small + transient + recoverable (tolerable, like human MOT) ⇒ the in-thesis solve is REDUNDANCY (soft
identity), not heavy appearance re-ID.

Measured here: (1) label-invariance probe (is scene prediction permutation-equivariant?); (2) cost-of-swap
rollout (action correctly-routed vs mis-routed in crossing windows) per entity × horizon, decomposed by action
type; (3) recovery after the window. Oracle identity is EVAL-ONLY. No re-ID built.

    python -m portability.combat_swap_cost
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from jepa.train import get_device
from sim import LEFT, RIGHT, UP, DOWN, NOOP, FIRE
import portability.combat_core as cc
from portability.combat_episodes import load_episodes, TANKS

W, H, PATCH = 200.0, 240.0, 8.0
HERE = os.path.dirname(os.path.abspath(__file__))
STACK, STRIDE = cc.STACK, cc.STRIDE
ROT_ACTS = (LEFT, RIGHT)


def _bind_true(m, dev, f, tanks):
    """bind slots from TRUE tank positions (clean localization, slot0=player, slot1=opponent) — isolates the
    identity question from localization. Eval-only."""
    fr = f.astype(np.float32) / 255.0; Z, idx = [], []
    with torch.no_grad():
        for t in range(STACK, len(f) - 1):
            stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            obs = torch.from_numpy(stk).float()[None].to(dev)
            sp = np.array([[tanks[t, 0, 0] / W * 2 - 1, tanks[t, 0, 1] / H * 2 - 1],
                           [tanks[t, 1, 0] / W * 2 - 1, tanks[t, 1, 1] / H * 2 - 1]], np.float32)
            Z.append(m.bind_cond(obs, torch.from_numpy(sp)[None].to(dev))[0].cpu().numpy()); idx.append(t)
    return np.array(Z), np.array(idx)


def _fit(Z, P):
    A = np.hstack([Z, np.ones((len(Z), 1))]); c, *_ = np.linalg.lstsq(A, P, rcond=None); return c


def _dec(c, z):
    return np.concatenate([z, [1.0]]) @ c


@torch.no_grad()
def _pred(m, zp, zc, act, dev, eff):
    win = torch.from_numpy(np.stack([zp, zc])).float()[None].to(dev)
    return zc + m.predictor(win, torch.tensor([int(act)]).to(dev), effector_slot=eff)[0].cpu().numpy()


@torch.no_grad()
def run(cal_eps=12, eval_eps=24, base=4000, K=8):
    dev = get_device()
    m = cc._model(dev); m.load_state_dict(torch.load(cc.CKPT, map_location=dev)["model"]); m.eval()
    # ---- readouts (slot0->player, slot1->opponent) on true-position binding ----
    Za, Pa = [], []
    for f, tanks, head, a, sh in load_episodes(cal_eps, base, decorrelate=True):
        if len(f) < STACK + 3:
            continue
        Z, idx = _bind_true(m, dev, f, tanks); Za.append(Z); Pa.append(tanks[idx])
    Za = np.concatenate(Za); Pa = np.concatenate(Pa)
    ro = {s: _fit(Za[:, s], Pa[:, s]) for s in range(2)}

    # ---- (1) label-invariance probe: is scene prediction permutation-equivariant? ----
    nsl = Za.shape[1]; perm = list(range(nsl)); perm[0], perm[1] = 1, 0
    eq_res, route_cost = [], []
    samp = Za[np.random.default_rng(0).integers(0, len(Za), 400)]
    for z in samp:
        zp = z  # window of identical slots is enough to probe the action+relational map
        for act in (NOOP, UP, LEFT):
            d_corr = _pred(m, zp, z, act, dev, 0)                      # action -> slot0 (player)
            d_perm_corr = _pred(m, zp[perm], z[perm], act, dev, 1)     # permute + route action to player (now idx1)
            d_perm_swap = _pred(m, zp[perm], z[perm], act, dev, 0)     # SWAP: permute but action still hits slot0
            base = np.linalg.norm(d_corr) + 1e-6
            eq_res.append(np.linalg.norm(d_corr[perm] - d_perm_corr) / base)         # ~0 ⇒ equivariant
            route_cost.append(np.linalg.norm(d_corr[perm] - d_perm_swap) / base)     # the action-routing term

    # ---- (2)+(3) cost-of-swap rollout: action correctly routed (oracle) vs mis-routed in crossing windows ----
    err = {cond: {e: [[] for _ in range(K)] for e in range(2)} for cond in ("oracle", "swap")}
    by_act = {"rot": {"oracle": [], "swap": []}, "trans": {"oracle": [], "swap": []}}   # 1-step pos err by action
    recov = []                                                         # per-step err after a swap window closes
    for f, tanks, head, a, sh in load_episodes(eval_eps, base + 100, decorrelate=True):
        if len(f) < STACK + K + 3:
            continue
        Z, idx = _bind_true(m, dev, f, tanks)
        d = np.array([np.hypot((tanks[t, 0, 0] - tanks[t, 1, 0]) / W * 84, (tanks[t, 0, 1] - tanks[t, 1, 1]) / H * 84)
                      for t in range(len(tanks))])
        cross = d < 1.5 * PATCH
        for j in range(1, len(Z) - K - 1):
            for cond in ("oracle", "swap"):
                zp, zc = Z[j - 1], Z[j]
                for s in range(K):
                    ti = idx[j] + s; act = a[min(ti, len(a) - 1)]
                    eff = 1 if (cond == "swap" and ti < len(cross) and cross[ti]) else 0
                    zn = _pred(m, zp, zc, act, dev, eff)
                    for e in range(2):
                        pe = _dec(ro[e], zn[e]); te = tanks[min(ti + 1, len(tanks) - 1), e, :2]
                        err[cond][e][s].append(float(np.hypot(pe[0] - te[0], pe[1] - te[1])))
                    if s == 0:                                          # 1-step player err split by action type
                        bucket = "rot" if act in ROT_ACTS else ("trans" if act in (UP, DOWN) else None)
                        if bucket:
                            pe = _dec(ro[0], zn[0]); te = tanks[min(ti + 1, len(tanks) - 1), 0, :2]
                            by_act[bucket][cond].append(float(np.hypot(pe[0] - te[0], pe[1] - te[1])))
                    zp, zc = zc, zn
            # recovery: a swap window that closes at j, then correct routing — track player err vs frames-after
            if j > 1 and cross[min(idx[j - 1], len(cross) - 1)] and not cross[min(idx[j], len(cross) - 1)]:
                zp, zc = Z[j - 1], Z[j]
                for s in range(K):
                    ti = idx[j] + s; zn = _pred(m, zp, zc, a[min(ti, len(a) - 1)], dev, 0)
                    pe = _dec(ro[0], zn[0]); te = tanks[min(ti + 1, len(tanks) - 1), 0, :2]
                    recov.append((s, float(np.hypot(pe[0] - te[0], pe[1] - te[1])))); zp, zc = zc, zn

    def med(cond, e, s):
        return float(np.median(err[cond][e][s])) if err[cond][e][s] else np.nan
    L = ["=" * 100, "COMBAT SWAP-COST — what does an identity swap cost the rollout? (predictor-native, eval-only oracle)",
         "-" * 100]
    L.append(f"  (1) LABEL-INVARIANCE PROBE (400 samples × 3 actions):")
    L.append(f"      perm-equivariance residual (action correctly routed): {np.median(eq_res):.4f}  "
             f"⇒ scene prediction is {'PERMUTATION-EQUIVARIANT (swap costs ~0 for scene)' if np.median(eq_res) < 0.02 else 'NOT equivariant'}")
    L.append(f"      action-routing term (the only swap cost, slot-space): {np.median(route_cost):.3f} "
             f"(rel. to step size)")
    L.append(f"  (2) COST-OF-SWAP ROLLOUT — median position err (sim px) by horizon; gap = swap − oracle:")
    L.append(f"      {'horizon':<9}" + "".join(f"{'h'+str(s+1):>10}" for s in range(K)))
    for e, nm in enumerate(TANKS):
        L.append(f"      {nm+' oracle':<16}" + "".join(f"{med('oracle',e,s):>10.1f}" for s in range(K)))
        L.append(f"      {nm+' swap':<16}" + "".join(f"{med('swap',e,s):>10.1f}" for s in range(K)))
        L.append(f"      {nm+' GAP':<16}" + "".join(f"{med('swap',e,s)-med('oracle',e,s):>+10.1f}" for s in range(K)))
    def mm(b, c):
        return float(np.median(by_act[b][c])) if by_act[b][c] else np.nan
    L.append(f"  (2b) 1-step PLAYER err by action type — ROTATION: oracle {mm('rot','oracle'):.1f} swap {mm('rot','swap'):.1f}"
             f" (gap {mm('rot','swap')-mm('rot','oracle'):+.1f}) | TRANSLATION: oracle {mm('trans','oracle'):.1f} "
             f"swap {mm('trans','swap'):.1f} (gap {mm('trans','swap')-mm('trans','oracle'):+.1f})")
    if recov:
        ra = np.array(recov); L.append(f"  (3) RECOVERY after a swap window closes (player err vs frames-after): "
                                       + " ".join(f"+{s}f {np.median(ra[ra[:,0]==s,1]):.1f}" for s in range(min(K, 6))))
    # verdict
    gap_tank = med('swap', 0, K - 1) - med('oracle', 0, K - 1)
    small = abs(gap_tank) < 2.0 and np.median(eq_res) < 0.02
    rot_cheap = (mm('rot', 'swap') - mm('rot', 'oracle')) < (mm('trans', 'swap') - mm('trans', 'oracle'))
    L.append("-" * 100)
    L.append(f"  VERDICT: {'swap cost SMALL + concentrated in action-routing (rotation mis-route ~free) ⇒ REDUNDANCY (soft identity) is the in-thesis solve' if small else 'swap cost LARGE/persistent ⇒ identity is load-bearing (appearance re-ID needed)'}")
    L.append("=" * 100)
    print("\n".join(L))
    rd = os.path.join(os.path.dirname(HERE), "results"); os.makedirs(rd, exist_ok=True)
    np.savez(os.path.join(rd, "combat_swap_cost.npz"),
             eq_residual=float(np.median(eq_res)), route_cost=float(np.median(route_cost)),
             err=json.dumps({c: {e: [med(c, e, s) for s in range(K)] for e in range(2)} for c in ("oracle", "swap")}),
             by_action=json.dumps({b: {c: mm(b, c) for c in ("oracle", "swap")} for b in ("rot", "trans")}),
             report="\n".join(L))
    print("saved results/combat_swap_cost.npz")


if __name__ == "__main__":
    run()
