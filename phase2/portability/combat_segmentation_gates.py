"""
Segmentation-lite STAGE 1 — CONVERGENCE test (cheap metrics first, the binder retrain is gated on these).

The one-root-cause model predicts fixing localization lifts localization + identity + agency together (binding
needs the binder retrain → run only if these three lift). Each reported vs its banked seed-limited baseline,
per-entity / per-episode, decorrelated. Plus the REQUIRED Pong/Breakout no-regression (those games are CLOSED).

    python -m portability.combat_segmentation_gates
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import torch
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from jepa.train import get_device
from portability.motion_seed import MotionSeed
from portability.seed_candidates import SeedCandidates
from portability.combat_episodes import load_episodes as combat_eps, TANKS
from portability.pong_episodes import load_episodes as pong_eps, ENT_ORDER as PONG_ENT
from portability.combat_agency_flow import breakout_eps, TRANSP_PONG, TRANSP_BO
from portability.combat_segmentation_precheck import _calib_resid, PATCH
from portability.g_seed import _hungarian

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 200.0, 240.0
SEEDS = [100, 300, 500, 700, 900, 1100, 1300, 1500]


def _assign(traj_norm, ents_sim):
    """per-episode Hungarian slot→entity by median distance in [-1,1] space. traj_norm (T,S,2), ents_sim (T,E,...)."""
    en = np.stack([ents_sim[..., 0] / W * 2 - 1, ents_sim[..., 1] / H * 2 - 1], -1)              # (T,E,2)
    S, E = traj_norm.shape[1], en.shape[1]
    cost = np.full((S, E), 1e3)
    for s in range(S):
        for e in range(E):
            d = np.linalg.norm(traj_norm[:, s] - en[:, e], axis=1)
            d = d[~np.isnan(d)]
            if len(d):
                cost[s, e] = np.median(d)
    return {s: e for s, e in _hungarian(cost)}, en


def combat_convergence():
    swap_all, agc_curl, loc = [], [], {nm: {"mov": [], "still": [], "all": []} for nm in TANKS}
    hit_flow = n_ep = 0
    for base in SEEDS:
        for f, tanks, head, acts, sh in combat_eps(2, base, decorrelate=True):
            if len(f) < 16:
                continue
            ms = MotionSeed(n_dynamic=2, num_actions=6)
            traj = ms.seed_positions(f)                                                # (T,2,2) [-1,1]
            s2e, en = _assign(traj, tanks)
            dpos = np.linalg.norm(np.diff(tanks, axis=0), axis=-1)
            # localization per tank (moving / still / all), affine-calibrated (baseline-comparable)
            for s, e in s2e.items():
                nm = TANKS[e]; ok = ~np.isnan(traj[:, s, 0])
                idx = np.where(ok)[0]
                if len(idx) < 4:
                    continue
                err = _calib_resid(traj[idx, s], tanks[idx, e])
                mv = np.array([dpos[min(i, len(dpos) - 1), e] > 0.5 for i in idx])
                loc[nm]["all"] += list(err); loc[nm]["mov"] += list(err[mv]); loc[nm]["still"] += list(err[~mv])
            # identity / swap: per frame, each slot's nearest tank vs its episode-dominant tank
            for s in range(2):
                nn = []
                for t in range(len(f)):
                    if np.isnan(traj[t, s, 0]):
                        continue
                    nn.append(int(np.argmin([np.linalg.norm(traj[t, s] - en[t, e]) for e in range(2)])))
                if nn:
                    dom = Counter(nn).most_common(1)[0][0]
                    swap_all.append(np.mean(np.array(nn) != dom))
            # agency: action→curl at the tracked position; does the effector land on the player?
            eff, r2 = ms.effector_by_flow(f, acts)
            agc_curl.append(float(r2["r2_curl"][eff]))
            hit_flow += int(s2e.get(eff, -1) == TANKS.index("tank")); n_ep += 1
    return dict(loc=loc, swap=float(np.mean(swap_all)), curl=float(np.mean(agc_curl)),
                hit=hit_flow / max(1, n_ep), n=n_ep)


def no_regress(game):
    dev = get_device()
    if game == "pong":
        eps = pong_eps(10, 0); order = PONG_ENT; ck = TRANSP_PONG; na = 4; nd = 3
    else:
        eps = breakout_eps(10, 0); order = ["ball", "paddle"]; ck = TRANSP_BO; na = 6; nd = 2
    tseed = SeedCandidates(dev, ck, num_actions=na)
    err_ms = {nm: [] for nm in order}; err_ts = {nm: [] for nm in order}
    for ep in eps:
        f, ents = ep[0], ep[1]
        if len(f) < 16:
            continue
        fr = f.astype(np.float32) / 255.0
        # motion seed
        ms = MotionSeed(n_dynamic=nd, num_actions=na); traj = ms.seed_positions(f)
        s2e, en = _assign(traj, ents[:, :, :2])
        for s, e in s2e.items():
            ok = ~np.isnan(traj[:, s, 0]); idx = np.where(ok)[0]
            if len(idx) >= 4:
                err_ms[order[e]] += list(_calib_resid(traj[idx, s], ents[idx, e, :2]))
        # transporter seed (current deployed)
        kp = tseed.keypoints(fr)
        tn = np.stack([ents[:, :, 0] / W * 2 - 1, ents[:, :, 1] / H * 2 - 1], -1)
        for e, nm in enumerate(order):
            ch = int(np.argmin([np.median(np.linalg.norm(kp[:, k] - tn[:, e], axis=1)) for k in range(kp.shape[1])]))
            err_ts[nm] += list(_calib_resid(kp[:, ch], ents[:, e, :2]))
    return {nm: (float(np.median(err_ms[nm])) if err_ms[nm] else float("nan"),
                 float(np.median(err_ts[nm])) if err_ts[nm] else float("nan")) for nm in order}


def run():
    cb = combat_convergence(); pong = no_regress("pong"); bo = no_regress("breakout")
    L = []
    L.append("=" * 98)
    L.append("SEGMENTATION-LITE STAGE 1 — convergence (motion-coherence seed + persistence) vs seed-limited baselines")
    L.append(f"COMBAT decorrelated, {cb['n']} episodes; affine-calibrated 84-px error, patch=8px")
    L.append("-" * 98)
    L.append("  (1) LOCALIZATION  (baseline raw keypoint: tank 1.25× / opp 1.72× patch; Stage-0 moving 0.47/0.43×)")
    for nm in TANKS:
        d = cb["loc"][nm]
        def md(v): return (np.median(v) if v else float("nan"))
        L.append(f"      {nm:9s}: all {md(d['all']):4.1f}px ({md(d['all'])/PATCH:.2f}×) | "
                 f"MOVING {md(d['mov']):4.1f}px ({md(d['mov'])/PATCH:.2f}×) | "
                 f"STILL {md(d['still']):4.1f}px ({md(d['still'])/PATCH:.2f}×, persistence-held)")
    L.append(f"  (2) IDENTITY/SWAP  baseline 53% → motion-seed + persistence: {100*cb['swap']:.0f}%")
    L.append(f"  (3) AGENCY  action→curl R² at the tracked tank: {cb['curl']:.3f}  "
             f"(baseline 0.042 at bad keypoint; ceiling 0.125 true-centred) | effector lands on player {100*cb['hit']:.0f}%")
    L.append("-" * 98)
    L.append("  NO-REGRESSION (CLOSED games — motion-seed must localize ≥ current Transporter seed; px, lower=better):")
    for game, res in [("pong", pong), ("breakout", bo)]:
        for nm, (m, ts) in res.items():
            flag = "OK" if (np.isnan(m) or m <= ts + 1.5) else "REGRESSION"
            L.append(f"      {game:8s} {nm:9s}: motion-seed {m:4.1f}px  vs  transporter {ts:4.1f}px   [{flag}]")
    # gate decision for the binder retrain
    loc_ok = all(np.median(cb["loc"][nm]["mov"]) / PATCH < 1.0 for nm in TANKS)
    swap_ok = cb["swap"] < 0.53; agc_ok = cb["curl"] > 0.042
    reg_ok = all((np.isnan(m) or m <= ts + 1.5) for res in [pong, bo] for (m, ts) in res.values())
    L.append("-" * 98)
    L.append(f"  CHEAP-CONVERGENCE GATE: localization<1×patch {'Y' if loc_ok else 'N'}, swap↓ {'Y' if swap_ok else 'N'}, "
             f"agency↑ {'Y' if agc_ok else 'N'}, no-regression {'Y' if reg_ok else 'N'} ⇒ "
             f"{'RETRAIN binder for the binding-separation metric' if (loc_ok and swap_ok and agc_ok and reg_ok) else 'DO NOT retrain — localize the miss'}")
    L.append("=" * 98)
    print("\n".join(L))
    rd = os.path.join(os.path.dirname(HERE), "results"); os.makedirs(rd, exist_ok=True)
    np.savez(os.path.join(rd, "combat_segmentation_gates.npz"),
             loc=json.dumps({nm: {k: (float(np.median(v)) if v else None) for k, v in cb["loc"][nm].items()} for nm in TANKS}),
             swap=cb["swap"], curl=cb["curl"], hit=cb["hit"], n=cb["n"],
             pong=json.dumps(pong), breakout=json.dumps(bo), report="\n".join(L))
    print("saved results/combat_segmentation_gates.npz")


if __name__ == "__main__":
    run()
