"""
Segmentation-lite STAGE 0 — CHEAP PRECHECK (gates the whole front-end build; measure only, build nothing).

Question: can MOTION-COHERENCE grouping (common fate — cluster pixels that move together) localize a tank
under the 8px conv-patch budget in maze clutter, where the two refuted appearance fixes failed (intensity-
centroid 1.25–1.86×, poisoned by static walls; window-widening dilutes)? Motion dodges clutter because
static walls don't move and fall out of the moving mask. Reuses the flow field already computed; no
appearance / pixel-VALUE segmentation, no tank/maze template — group what moves, take the moving-region
centroid. Controls: STANDSTILL (a stopped tank is lost by motion grouping — sizes the persistence need, not
yet a fail) and CROSSING (two close tanks merging into one blob — the correspondence stress case).

Pre-committed Stage-0 decision: a MOVING tank localizes < 1× patch ⇒ the lever clears the clutter → build
Stage 1. Can't get under budget even while moving ⇒ tank scale is below the motion-segmentation floor in
this clutter; localize that and STOP (do not build the front-end blind).

    python -m portability.combat_segmentation_precheck
"""
from __future__ import annotations
import os, sys, json
import numpy as np
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from portability.combat_rotation_probe import farneback
from portability.combat_episodes import load_episodes, TANKS
from portability.g_seed_combat import W, H, TANK_84, PATCH_84

PATCH = PATCH_84                                              # 8px conv-read budget, in 84-INPUT space


def _proposals(flow_t, min_area=4):
    """common-fate object proposals from one flow field: moving mask (magnitude over an ADAPTIVE noise floor —
    a motion floor, not a pixel-value/appearance constant) → connected components → motion-weighted centroid.
    Returns list of (cx, cy, area) in 84-px."""
    mag = np.hypot(flow_t[..., 0], flow_t[..., 1])
    thr = max(0.5, float(np.percentile(mag, 92)))            # static maze ≈ 0 flow; floor adapts when much moves
    lab, n = ndimage.label(mag > thr)
    out = []
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        if len(xs) < min_area:
            continue
        w = mag[ys, xs]; ws = w.sum() + 1e-9
        out.append(((xs * w).sum() / ws, (ys * w).sum() / ws, len(xs)))
    return out


def _match(props, tanks_84):
    """assign each proposal centroid to the nearest true tank (eval-only); return per-tank nearest-proposal
    distance (84-px) and whether a proposal lies within 1.5× patch (else the tank is 'lost')."""
    res = {}
    for e in range(len(tanks_84)):
        if not props:
            res[e] = (np.inf, None); continue
        d = [np.hypot(p[0] - tanks_84[e][0], p[1] - tanks_84[e][1]) for p in props]
        j = int(np.argmin(d)); res[e] = (d[j], props[j])
    return res


def _calib_resid(seed_norm, true_sim):
    """affine-calibrated residual in 84-px (same metric as g_seed_combat._resid_84) over a subset of frames:
    seed_norm (M,2) in [-1,1], true_sim (M,2) sim coords."""
    if len(seed_norm) < 4:
        return np.array([])
    s = (np.asarray(seed_norm) + 1) / 2 * 84.0
    t = np.stack([np.asarray(true_sim)[:, 0] / W * 84.0, np.asarray(true_sim)[:, 1] / H * 84.0], -1)
    res = np.zeros(len(s))
    with np.errstate(all="ignore"):
        for ax in range(2):
            if s[:, ax].std() < 1e-2 or t[:, ax].std() < 1e-6:
                continue
            A = np.vstack([(s[:, ax] - s[:, ax].mean()) / s[:, ax].std(), np.ones(len(s))]).T
            c = np.linalg.lstsq(A, t[:, ax], rcond=1e-6)[0]; res += (A @ c - t[:, ax]) ** 2
    return np.sqrt(res)


def run(n_eps=16, base=900):
    raw = {nm: {"mov": [], "still": []} for nm in TANKS}      # raw euclidean err (84px), moving vs still
    calib_pairs = {nm: {"seed": [], "true": []} for nm in TANKS}   # for affine-calibrated err (baseline-comparable)
    lost_still = {nm: [0, 0] for nm in TANKS}                 # [lost, total] on still frames (standstill control)
    cross_close = cross_merge = 0                            # crossing control
    n_props = []
    for f, tanks, head, acts, sh in load_episodes(n_eps, base, decorrelate=True):
        if len(f) < 16:
            continue
        flow = farneback(f.astype(np.uint8) if f.max() > 1 else (f * 255).astype(np.uint8))   # (T-1,84,84,2)
        dpos = np.linalg.norm(np.diff(tanks, axis=0), axis=-1)                                  # (T-1,2) sim/frame
        for t in range(flow.shape[0]):
            props = _proposals(flow[t]); n_props.append(len(props))
            tk84 = [[tanks[t, e, 0] / W * 84.0, tanks[t, e, 1] / H * 84.0] for e in range(len(TANKS))]
            m = _match(props, tk84)
            # crossing control: tanks close in 84-px, do their proposals merge?
            dt = np.hypot(tk84[0][0] - tk84[1][0], tk84[0][1] - tk84[1][1])
            if dt < 1.5 * PATCH:
                cross_close += 1
                p0, p1 = m[0][1], m[1][1]
                if p0 is not None and p1 is not None and p0 is p1:
                    cross_merge += 1
            for e, nm in enumerate(TANKS):
                d, p = m[e]; moving = dpos[t, e] > 0.5
                if moving:
                    if p is not None and d < 1.5 * PATCH:                       # localized
                        raw[nm]["mov"].append(d)
                        calib_pairs[nm]["seed"].append([p[0] / 84 * 2 - 1, p[1] / 84 * 2 - 1])
                        calib_pairs[nm]["true"].append([tanks[t, e, 0], tanks[t, e, 1]])
                    # else: a moving tank with no nearby proposal — counted as a miss only via the budget gate
                else:
                    lost_still[nm][1] += 1
                    if p is None or d >= 1.5 * PATCH:
                        lost_still[nm][0] += 1
                    else:
                        raw[nm]["still"].append(d)
    # ---- report ----
    L = []
    L.append("=" * 92)
    L.append("SEGMENTATION-LITE STAGE 0 — motion-coherence localization precheck (84-INPUT space, patch=8px)")
    L.append(f"decorrelated, {n_eps} eps; budget = seed err / patch < 1×  (refuted: centroid 1.25–1.86×, raw 1.25/1.72×)")
    L.append("-" * 92)
    out = {}
    for nm in TANKS:
        mv = np.array(raw[nm]["mov"]); cal = _calib_resid(calib_pairs[nm]["seed"], calib_pairs[nm]["true"])
        raw_med = float(np.median(mv)) if len(mv) else float("nan")
        cal_med = float(np.median(cal)) if len(cal) else float("nan")
        ls = lost_still[nm]
        L.append(f"  {nm:9s}: MOVING raw {raw_med:4.1f}px ({raw_med/PATCH:.2f}× patch) | "
                 f"calib {cal_med:4.1f}px ({cal_med/PATCH:.2f}× patch)  "
                 f"[n_mov_localized {len(mv)}]")
        L.append(f"             STANDSTILL control: lost {ls[0]}/{ls[1]} still-frames "
                 f"({100*ls[0]/max(1,ls[1]):.0f}% — sizes persistence need)")
        out[nm] = dict(raw_mov=raw_med, calib_mov=cal_med, raw_patch=raw_med / PATCH, calib_patch=cal_med / PATCH,
                       n_mov=len(mv), still_lost=ls[0], still_tot=ls[1])
    merge_rate = cross_merge / max(1, cross_close)
    L.append("-" * 92)
    L.append(f"  CROSSING control: {cross_merge}/{cross_close} close-encounters merge two tanks into one blob "
             f"({100*merge_rate:.0f}%)")
    L.append(f"  proposals/frame: median {int(np.median(n_props))} (2 tanks + shells expected)")
    # decision
    movpatch = [out[nm]["raw_patch"] for nm in TANKS]
    under = all(p < 1.0 for p in movpatch)
    L.append("-" * 92)
    L.append(f"  STAGE-0 DECISION: moving-tank localization { {nm: round(out[nm]['raw_patch'],2) for nm in TANKS} } "
             f"⇒ {'UNDER budget → BUILD Stage 1' if under else 'OVER budget → motion-seg floor; STOP, do not build blind'}")
    L.append("=" * 92)
    print("\n".join(L))
    os.makedirs(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2", "results"),
                exist_ok=True) if False else None
    rd = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(rd, exist_ok=True)
    np.savez(os.path.join(rd, "combat_segmentation_precheck.npz"),
             summary=json.dumps(out), merge_rate=merge_rate, cross_close=cross_close,
             median_props=float(np.median(n_props)), under_budget=under, report="\n".join(L))
    print("saved results/combat_segmentation_precheck.npz")
    return out, under


if __name__ == "__main__":
    run()
