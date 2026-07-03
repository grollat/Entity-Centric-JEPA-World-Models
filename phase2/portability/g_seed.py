"""
G-seed GATE — the PROBING phase (game-specific eval is allowed HERE only). The game-general EntitySeed
produces n_seed slot positions with NO names. Here we use true state (EVAL-ONLY) to:
  (a) check the generic effector-detector lands on the TRUE effector (my_paddle),
  (b) Hungarian-match the unnamed slots to the true entities and report per-entity calibrated px error,
  (c) check assignment is stable across episodes (slot identity is consistent).
Names (ball/paddle/opponent) appear ONLY in this report.

    python -m portability.g_seed
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from portability.seed_candidates import SeedCandidates
from portability.pong_episodes import load_episodes, ENT_ORDER
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from jepa.train import get_device

CKPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "transporter_pong.pt")
W, H = 200.0, 240.0


def _hungarian(cost):
    try:
        from scipy.optimize import linear_sum_assignment
        r, c = linear_sum_assignment(cost)
        return list(zip(r.tolist(), c.tolist()))
    except Exception:                                    # greedy fallback (fine for tiny n)
        cost = cost.copy(); pairs = []
        for _ in range(min(cost.shape)):
            i, j = np.unravel_index(np.argmin(cost), cost.shape)
            pairs.append((int(i), int(j))); cost[i, :] = 1e9; cost[:, j] = 1e9
        return pairs


def _norm_cost(kp_xy, true_xy):
    """robust ASSIGNMENT cost: median Euclidean distance in [-1,1] frame-norm space (no per-pair fit, so
    no rank-deficiency blow-up on constant axes). true_xy in sim coords -> normalized."""
    tn = np.stack([true_xy[:, 0] / W * 2 - 1, true_xy[:, 1] / H * 2 - 1], -1)
    return float(np.median(np.linalg.norm(kp_xy - tn, axis=1)))


def _affine_resid(kp_xy, true_xy):
    """per-axis affine kp->true for REPORTING px error; guard a (near-)constant kp axis (no info to fit ->
    contributes 0 so it can't blow up)."""
    res = np.zeros(len(kp_xy))
    with np.errstate(all="ignore"):
        for ax in range(2):
            kx = kp_xy[:, ax]
            if kx.std() < 1e-2 or true_xy[:, ax].std() < 1e-6:   # degenerate/constant axis — no fit, skip
                continue
            A = np.vstack([(kx - kx.mean()) / kx.std(), np.ones(len(kx))]).T   # conditioned
            c = np.linalg.lstsq(A, true_xy[:, ax], rcond=1e-6)[0]
            res = res + (A @ c - true_xy[:, ax]) ** 2
    return float(np.median(np.sqrt(res)))


def run(n_eps=16, base_seed=700, n_seed=3):
    dev = get_device(); seed = SeedCandidates(dev, CKPT, num_actions=4)   # CKPT here = transporter_pong.pt (L22)
    eps = load_episodes(n_eps, base_seed=base_seed, kind="mix")
    eff_hits, per_entity_err = 0, {n: [] for n in ENT_ORDER}
    assign_stable = []
    for f, ents, acts in eps:
        if len(f) < 30:
            continue
        fr = f.astype(np.float32) / 255.0
        seed_xy = seed.seed_positions(fr, acts, n_seed)                  # (T,n_seed,2); slot0 = effector
        true = ents[:, :, :2]                                            # (T,3,2) sim coords
        # robust assignment cost (normalized euclidean); per-entity PX reported separately (guarded affine)
        cost = np.array([[_norm_cost(seed_xy[:, s, :], true[:, e, :])
                          for e in range(len(ENT_ORDER))] for s in range(n_seed)])
        pairs = _hungarian(cost)                                         # [(slot, entity)]
        slot_to_ent = {s: e for s, e in pairs}
        # (a) effector = slot 0; does it match the true effector (entity 'paddle', index 1)?
        eff_ent = slot_to_ent.get(0, -1)
        eff_hits += int(ENT_ORDER[eff_ent] == "paddle") if eff_ent >= 0 else 0
        # (b) per-entity PX error  (c) record assignment signature
        for s, e in pairs:
            per_entity_err[ENT_ORDER[e]].append(_affine_resid(seed_xy[:, s, :], true[:, e, :]))
        assign_stable.append(tuple(sorted(slot_to_ent.items())))
    from collections import Counter
    mode, modecount = Counter(assign_stable).most_common(1)[0]
    stab = 100 * modecount / len(assign_stable)
    print("=" * 72)
    print(f"G-seed (probing) — {len(assign_stable)} eps, n_seed={n_seed}")
    print(f"  effector-detector hits true effector (my_paddle): {eff_hits}/{len(assign_stable)} "
          f"({100*eff_hits/len(assign_stable):.0f}%)")
    print(f"  slot↔entity assignment stability: {stab:.0f}%  (mode {mode})")
    for n in ENT_ORDER:
        e = per_entity_err[n]
        if e:
            print(f"  {n:9s}: median {np.median(e):5.1f}px  (n={len(e)})")
    print("=" * 72)
    np.savez(os.path.join(_PHASE1.replace('phase1','phase2'), "results", "g_seed.npz"),
             eff_hits=eff_hits, n=len(assign_stable), stab=stab,
             err={n: np.array(per_entity_err[n]) for n in ENT_ORDER})


if __name__ == "__main__":
    run()
