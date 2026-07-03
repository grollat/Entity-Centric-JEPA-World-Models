"""
G-seed for COMBAT (probing phase). Does the game-general seed localize the two TANKS — player via the
effector-detector (action-correlation, num_actions=6), enemy via objectness — despite 2 identical roaming
tanks + maze + shells? n_seed=2 (tanks only) for this first test; shells (variable count) come next.
The per-CHANNEL Transporter eval is pessimistic when identical tanks swap channels; THIS (seed selection +
per-episode latched channels + slot↔tank match) is the metric that matters downstream.

    python -m portability.g_seed_combat
"""
from __future__ import annotations
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from jepa.train import get_device
from portability.seed_candidates import SeedCandidates
from portability.combat_episodes import load_episodes, TANKS
from portability.g_seed import _norm_cost, _hungarian          # reuse robust slot↔tank match

TRANSP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "transporter_combat.pt")
W, H = 200.0, 240.0
TANK_84, PATCH_84 = 5.0, 8.0          # tank extent and conv read, in the 84-INPUT space (the binder's space)


def _resid_84(seed_slot, true_tank):
    """per-frame localization error in 84-INPUT-space px (where the binder reads), affine-calibrated per axis.
    seed_slot (T,2) in [-1,1]; true_tank (T,2) in sim → both to 84-px, then residual."""
    s = (seed_slot + 1) / 2 * 84.0
    t = np.stack([true_tank[:, 0] / W * 84.0, true_tank[:, 1] / H * 84.0], -1)
    res = np.zeros(len(s))
    with np.errstate(all="ignore"):
        for ax in range(2):
            if s[:, ax].std() < 1e-2 or t[:, ax].std() < 1e-6:
                continue
            A = np.vstack([(s[:, ax] - s[:, ax].mean()) / s[:, ax].std(), np.ones(len(s))]).T
            c = np.linalg.lstsq(A, t[:, ax], rcond=1e-6)[0]; res += (A @ c - t[:, ax]) ** 2
    return np.sqrt(res)


def run(n_eps=16, base=700, n_seed=2, refine=None):
    dev = get_device(); seed = SeedCandidates(dev, TRANSP, num_actions=6, refine=refine)   # Combat: 6 actions
    eff_hits = 0; n = 0
    err = {nm: {"all": [], "mov": [], "still": []} for nm in TANKS}; assign = []
    for f, tanks, head, acts, sh in load_episodes(n_eps, base):
        if len(f) < 30:
            continue
        fr = f.astype(np.float32) / 255.0
        seed_xy = seed.seed_positions(fr, acts, n_seed)
        cost = np.array([[_norm_cost(seed_xy[:, s], tanks[:, e]) for e in range(len(TANKS))] for s in range(n_seed)])
        pairs = _hungarian(cost); s2e = {s: e for s, e in pairs}
        eff_hits += int(TANKS[s2e.get(0, -1)] == "tank"); n += 1
        for s, e in pairs:
            r = _resid_84(seed_xy[:, s], tanks[:, e])                 # (T,) 84-px
            mot = np.concatenate([[0], np.linalg.norm(np.diff(tanks[:, e], axis=0), axis=1)])  # sim px/frame
            mov = mot > 0.5
            err[TANKS[e]]["all"] += list(r); err[TANKS[e]]["mov"] += list(r[mov]); err[TANKS[e]]["still"] += list(r[~mov])
        assign.append(tuple(sorted(s2e.items())))
    from collections import Counter
    mode, mc = Counter(assign).most_common(1)[0]
    print("=" * 78); print(f"G-seed COMBAT — {n} eps, n_seed={n_seed} (tanks); error in 84-INPUT-space px "
                            f"(tank extent ~{TANK_84:.0f}px, conv patch {PATCH_84:.0f}px)")
    print(f"  effector-detector hits the PLAYER: {eff_hits}/{n} ({100*eff_hits/n:.0f}%)  | slot↔tank stability {100*mc/n:.0f}%")
    for nm in TANKS:
        d = err[nm]
        def fmt(v): return f"{np.median(v):4.1f}px ({np.median(v)/TANK_84:.1f}×ext {np.median(v)/PATCH_84:.1f}×patch)" if v else "n/a"
        print(f"  {nm:9s}: all {fmt(d['all'])} | MOVING {fmt(d['mov'])} | STILL {fmt(d['still'])}  "
              f"(moving {100*len(d['mov'])//max(1,len(d['all']))}% of frames)")
    print("=" * 78)


if __name__ == "__main__":
    run()
