"""
Combat build-1 CHEAP PRECHECKS (gate the binder retrain — run BEFORE training anything).
  (1) Combat localization per tank, MOVING and STILL, fused+tracked seed: err / conv-patch < 1×.
  (2) Pong/Breakout NO-REGRESSION: still/slow entities back to baseline (paddle ~0.2px, opp ~0.1px) — the
      fusion must restore what motion-only regressed.
  (3) Tracker: track-position error (first-cut 11.8px → ~3px), swap-through-CROSSING (baseline 53% / merge
      68% → down), standstill persistence (Stage-0 loss 44–59% → down).
Only if these pass do we retrain the binder and run the separation gate.

    python -m portability.combat_fused_precheck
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
from portability.fused_seed import FusedTrackerSeed
from portability.seed_candidates import SeedCandidates
from portability.combat_episodes import load_episodes as combat_eps, TANKS
from portability.pong_episodes import load_episodes as pong_eps, ENT_ORDER as PONG_ENT
from portability.combat_agency_flow import breakout_eps, TRANSP_PONG, TRANSP_BO
from portability.combat_segmentation_precheck import _calib_resid, PATCH

HERE = os.path.dirname(os.path.abspath(__file__))
TRANSP_COMBAT = os.path.join(HERE, "transporter_combat.pt")
W, H = 200.0, 240.0
SEEDS = [100, 300, 500, 700, 900, 1100, 1300, 1500]


def _nearest_track(dets, xy84):
    """(id, pos, dist) of the track nearest to xy84; (None, None, inf) if no tracks."""
    if not dets:
        return None, None, np.inf
    d = [np.hypot(det[1][0] - xy84[0], det[1][1] - xy84[1]) for det in dets]
    j = int(np.argmin(d)); return dets[j][0], dets[j][1], d[j]


def combat(seeds=SEEDS):
    dev = get_device()
    loc = {nm: {"mov": [], "still": []} for nm in TANKS}
    cal = {nm: {"seed": [], "true": []} for nm in TANKS}
    still_localized = {nm: [0, 0] for nm in TANKS}                # [localized, total] on still frames
    track_err = []; swap_cross = [0, 0]; merge = [0, 0]
    for base in seeds:
        for f, tanks, head, acts, sh in combat_eps(2, base, decorrelate=True):
            if len(f) < 16:
                continue
            fts = FusedTrackerSeed(dev, TRANSP_COMBAT, num_actions=6, max_tracks=4)
            per_frame = fts.tracks(f)
            dpos = np.linalg.norm(np.diff(tanks, axis=0), axis=-1)
            near_id = {nm: [] for nm in TANKS}
            for t in range(min(len(per_frame), len(tanks))):
                dets = per_frame[t]
                tk = [[tanks[t, e, 0] / W * 84, tanks[t, e, 1] / H * 84] for e in range(2)]
                close = np.hypot(tk[0][0] - tk[1][0], tk[0][1] - tk[1][1]) < 1.5 * PATCH
                ids_here = []
                for e, nm in enumerate(TANKS):
                    tid, pos, d = _nearest_track(dets, tk[e]); ids_here.append(tid)
                    near_id[nm].append(tid)
                    mv = dpos[min(t, len(dpos) - 1), e] > 0.5
                    if d < 1.5 * PATCH:
                        track_err.append(d)
                        (loc[nm]["mov"] if mv else loc[nm]["still"]).append(d)
                        cal[nm]["seed"].append([pos[0] / 84 * 2 - 1, pos[1] / 84 * 2 - 1])
                        cal[nm]["true"].append([tanks[t, e, 0], tanks[t, e, 1]])
                    if not mv:
                        still_localized[nm][1] += 1; still_localized[nm][0] += int(d < 1.5 * PATCH)
                if close:
                    merge[1] += 1; merge[0] += int(ids_here[0] is not None and ids_here[0] == ids_here[1])
            # swap-through-crossing: per tank, nearest-track-id flips vs its episode-dominant id, on close frames
            dom = {nm: (Counter([i for i in near_id[nm] if i is not None]).most_common(1)[0][0]
                        if any(i is not None for i in near_id[nm]) else None) for nm in TANKS}
            for t in range(min(len(per_frame), len(tanks))):
                tk = [[tanks[t, e, 0] / W * 84, tanks[t, e, 1] / H * 84] for e in range(2)]
                if np.hypot(tk[0][0] - tk[1][0], tk[0][1] - tk[1][1]) < 1.5 * PATCH:
                    for e, nm in enumerate(TANKS):
                        if dom[nm] is not None and t < len(near_id[nm]):
                            swap_cross[1] += 1; swap_cross[0] += int(near_id[nm][t] != dom[nm])
    summ = {}
    for nm in TANKS:
        c = _calib_resid(cal[nm]["seed"], cal[nm]["true"])
        summ[nm] = dict(mov=float(np.median(loc[nm]["mov"])) if loc[nm]["mov"] else np.nan,
                        still=float(np.median(loc[nm]["still"])) if loc[nm]["still"] else np.nan,
                        calib=float(np.median(c)) if len(c) else np.nan,
                        still_loss=1 - still_localized[nm][0] / max(1, still_localized[nm][1]))
    return dict(loc=summ, track_err=float(np.median(track_err)),
                swap_cross=swap_cross[0] / max(1, swap_cross[1]), merge=merge[0] / max(1, merge[1]))


def no_regress(game):
    dev = get_device()
    if game == "pong":
        eps = pong_eps(10, 0); order = PONG_ENT; ck = TRANSP_PONG; na = 4; nt = 4
    else:
        eps = breakout_eps(10, 0); order = ["ball", "paddle"]; ck = TRANSP_BO; na = 6; nt = 3
    res = {nm: {"fused": [], "transp": []} for nm in order}
    tseed = SeedCandidates(dev, ck, num_actions=na)
    for ep in eps:
        f, ents = ep[0], ep[1]
        if len(f) < 16:
            continue
        fts = FusedTrackerSeed(dev, ck, num_actions=na, max_tracks=nt); per_frame = fts.tracks(f)
        kp = tseed.keypoints(f.astype(np.float32) / 255.0)
        tn = np.stack([ents[:, :, 0] / W * 2 - 1, ents[:, :, 1] / H * 2 - 1], -1)
        for e, nm in enumerate(order):
            s_f, t_f, s_t, t_t = [], [], [], []
            ch = int(np.argmin([np.median(np.linalg.norm(kp[:, k] - tn[:, e], axis=1)) for k in range(kp.shape[1])]))
            for t in range(min(len(per_frame), len(ents))):
                xy = [ents[t, e, 0] / W * 84, ents[t, e, 1] / H * 84]
                _, pos, d = _nearest_track(per_frame[t], xy)
                if d < 1.5 * PATCH:
                    s_f.append([pos[0] / 84 * 2 - 1, pos[1] / 84 * 2 - 1]); t_f.append(ents[t, e, :2])
            res[nm]["fused"] = _calib_resid(s_f, t_f)
            res[nm]["transp"] = _calib_resid(kp[:, ch], ents[:, e, :2])
    return {nm: (float(np.median(res[nm]["fused"])) if len(res[nm]["fused"]) else np.nan,
                 float(np.median(res[nm]["transp"])) if len(res[nm]["transp"]) else np.nan) for nm in order}


def run():
    cb = combat(); pong = no_regress("pong"); bo = no_regress("breakout")
    L = ["=" * 96, "COMBAT BUILD-1 PRECHECKS — fused motion⊕appearance localizer + real tracker (gate the retrain)",
         "-" * 96, "  (1) COMBAT localization (fused+tracked); budget < 1× patch (8px); baseline raw 1.25×/1.72×"]
    for nm in TANKS:
        d = cb["loc"][nm]
        L.append(f"      {nm:9s}: MOVING {d['mov']:4.1f}px ({d['mov']/PATCH:.2f}×) | STILL {d['still']:4.1f}px "
                 f"({d['still']/PATCH:.2f}×) | calib {d['calib']:4.1f}px ({d['calib']/PATCH:.2f}×) | "
                 f"still-loss {100*d['still_loss']:.0f}%")
    L.append(f"  (3) TRACKER: track-err {cb['track_err']:.1f}px (first-cut 11.8) | swap-through-crossing "
             f"{100*cb['swap_cross']:.0f}% (baseline 53%) | crossing-merge {100*cb['merge']:.0f}% (Stage-0 68%)")
    L.append("-" * 96)
    L.append("  (2) NO-REGRESSION (fused vs current Transporter seed; px, must be ≈ baseline):")
    for game, r in [("pong", pong), ("breakout", bo)]:
        for nm, (fu, ts) in r.items():
            ok = np.isnan(fu) or fu <= ts + 1.0
            L.append(f"      {game:8s} {nm:9s}: fused {fu:4.1f}px  vs  transporter {ts:4.1f}px   [{'OK' if ok else 'REGRESSION'}]")
    loc_ok = all(cb["loc"][nm]["mov"] / PATCH < 1.0 and cb["loc"][nm]["still"] / PATCH < 1.0 for nm in TANKS)
    reg_ok = all((np.isnan(fu) or fu <= ts + 1.0) for r in [pong, bo] for (fu, ts) in r.values())
    trk_ok = cb["track_err"] < 6.0 and cb["swap_cross"] < 0.53
    L.append("-" * 96)
    L.append(f"  GATE: localization<1× {'Y' if loc_ok else 'N'} | no-regression {'Y' if reg_ok else 'N'} | "
             f"tracker {'Y' if trk_ok else 'N'} ⇒ {'RETRAIN binder + run separation gate' if (loc_ok and reg_ok and trk_ok) else 'DO NOT retrain — localize the residual'}")
    L.append("=" * 96)
    print("\n".join(L))
    rd = os.path.join(os.path.dirname(HERE), "results"); os.makedirs(rd, exist_ok=True)
    np.savez(os.path.join(rd, "combat_fused_localizer.npz"),
             combat=json.dumps(cb["loc"]), track_err=cb["track_err"], swap_cross=cb["swap_cross"],
             merge=cb["merge"], pong=json.dumps(pong), breakout=json.dumps(bo), report="\n".join(L))
    print("saved results/combat_fused_localizer.npz")
    return loc_ok and reg_ok and trk_ok


if __name__ == "__main__":
    run()
