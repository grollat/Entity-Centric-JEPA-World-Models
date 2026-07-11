"""
Combat build-2 — orientation-based agency-identity. STAGE 0 GATE first (cheap): does the per-track
shape-moment Δθ↔action signal survive MIXED translation+rotation play? The precheck's +0.55 was on solo
rotation-dominant data (window ~stationary → static walls cancel in Δθ). In real play the tank translates,
the window slides over CHANGING walls, and that cancellation weakens. Measure Δθ↔action in mixed play
(single tank, decorrelated) per the consumer window (N≈15) vs the solo +0.55 baseline, with a
translation-only control. Only if it holds do we build the crossing mechanism (Stage 1).

    python -m portability.combat_orientation_agency          # Stage 0 gate
"""
from __future__ import annotations
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from scipy import ndimage
from sim import CombatCore, Renderer, LEFT, RIGHT, UP, DOWN
from sim.combat import CombatConfig
import portability.combat_episodes as ce
from portability.combat_rotation_observability import _moments

W, H, TANK = 200.0, 240.0, 12.0
HERE = os.path.dirname(os.path.abspath(__file__))
ROT = {LEFT: -1, RIGHT: +1}


def mixed_player_data(seed):
    """real roam play (translation+rotation, decorrelated enemy). Returns player-centred data + hi-res replay
    + clean mask (enemy/shell outside the player window)."""
    f84, tanks, head, acts, shells = ce.episode(seed, decorrelate=True)
    g = CombatCore(CombatConfig(opp_independent=True)); g.reset(seed); rhi = Renderer(g, 240, 200, grayscale=True)
    hi = []
    for a in acts:
        hi.append(rhi.render().copy()); g.step(int(a))
    hi = np.array(hi, np.uint8)
    clean = []
    for t in range(len(acts)):
        ok = abs(tanks[t, 1, 0] - tanks[t, 0, 0]) > 2 * TANK or abs(tanks[t, 1, 1] - tanks[t, 0, 1]) > 2 * TANK
        for (sx, sy, *_ ) in shells[t]:
            if abs(sx - tanks[t, 0, 0]) < 2 * TANK and abs(sy - tanks[t, 0, 1]) < 2 * TANK:
                ok = False
        clean.append(ok)
    return f84, hi, tanks, head, np.asarray(acts, int), np.asarray(clean, bool)


def _axis_dtheta(imgs, ctr, scaleW, scaleH, Rsim=1.6 * TANK, register=False):
    """per-frame principal-axis θ at the (moving) tracked centre; Δθ = wrapped frame diff (mod π).
    register=True: re-centre the window on the patch intensity-centroid before moments (translation-robust)."""
    R = Rsim / W * scaleW
    th = np.full(len(imgs), np.nan)
    for t in range(len(imgs)):
        cx, cy = ctr[t, 0] / W * scaleW, ctr[t, 1] / H * scaleH
        if register:                                   # one centroid step to lock onto the blob, then moments
            mo0 = _moments(imgs[t].astype(np.float64), cx, cy, R)
            # recompute centre as intensity centroid in the window
            Hh, Ww = imgs[t].shape
            x0, x1 = max(0, int(cx - R)), min(Ww, int(cx + R) + 1); y0, y1 = max(0, int(cy - R)), min(Hh, int(cy + R) + 1)
            sub = imgs[t][y0:y1, x0:x1].astype(np.float64)
            if sub.sum() > 1e-6:
                ys, xs = np.mgrid[y0:y1, x0:x1]; w = sub / sub.sum(); cx, cy = (w * xs).sum(), (w * ys).sum()
        mo = _moments(imgs[t].astype(np.float64), cx, cy, R)
        if mo is not None:
            th[t] = mo[0]
    thu = np.unwrap(th[~np.isnan(th)], period=np.pi)
    out = np.full(len(imgs), np.nan); out[~np.isnan(th)] = thu
    dth = np.concatenate([[0], np.diff(out)])
    return out, dth


def _motion_axis_dtheta(imgs, ctr, scaleW, scaleH, Rsim=1.6 * TANK):
    """TRANSLATION-ROBUST read: isolate the tank from static walls via its MOTION mask (frame-diff; walls
    don't move), take the moving component nearest the tracked centre, then moments on the CURRENT intensity
    in that blob's bbox → orientation θ. Game-general (motion, not value). Δθ = wrapped frame diff."""
    R = Rsim / W * scaleW; th = np.full(len(imgs), np.nan)
    for t in range(1, len(imgs)):
        cx, cy = ctr[t, 0] / W * scaleW, ctr[t, 1] / H * scaleH
        diff = np.abs(imgs[t].astype(np.float64) - imgs[t - 1].astype(np.float64))
        if diff.max() < 1:
            continue
        lab, n = ndimage.label(diff > max(8, np.percentile(diff, 98)))
        best, bd = None, 1e9
        for i in range(1, n + 1):
            ys, xs = np.where(lab == i)
            if len(xs) < 3:
                continue
            d = np.hypot(xs.mean() - cx, ys.mean() - cy)
            if d < bd and d < 1.5 * R:
                bd, best = d, (ys, xs)
        if best is None:
            continue
        ys, xs = best; pad = 2
        y0, y1 = max(0, ys.min() - pad), ys.max() + pad; x0, x1 = max(0, xs.min() - pad), xs.max() + pad
        mo = _moments(imgs[t].astype(np.float64), (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) / 2 + pad)
        if mo is not None:
            th[t] = mo[0]
    thu = np.unwrap(th[~np.isnan(th)], period=np.pi); out = np.full(len(imgs), np.nan); out[~np.isnan(th)] = thu
    return out, np.concatenate([[0], np.diff(out)])


def _wincorr(dth, sgn, clean, N=15):
    pair = clean.copy(); pair[1:] &= clean[:-1]; pair &= ~np.isnan(dth)
    dthz = np.where(np.isnan(dth), 0, dth)
    ker = np.ones(N); sw = np.convolve(dthz * pair, ker, "same"); aw = np.convolve(sgn * pair, ker, "same")
    m = pair & (np.abs(aw) > 0)
    return float(np.corrcoef(sw[m], aw[m])[0, 1]) if m.sum() > 5 else float("nan"), int(m.sum())


def stage0(n_eps=12, base=3000, N=15):
    # modes: fixed window (spec's naive read), centroid-register (spec's named fix), motion-mask (translation-robust)
    modes = {"fixed": dict(reg=False), "centroid-reg": dict(reg=True), "motion-mask": dict(motion=True)}
    res = {}
    for src in ["hi200", "in84"]:
        scaleW, scaleH = (200, 240) if src == "hi200" else (84, 84)
        for mname, mo in modes.items():
            corrs, ctrls, mags = [], [], []
            for ep in range(n_eps):
                f84, hi, tanks, head, acts, clean = mixed_player_data(base + ep)
                if len(acts) < 30:
                    continue
                imgs = hi if src == "hi200" else f84
                if mo.get("motion"):
                    _, dth = _motion_axis_dtheta(imgs, tanks[:, 0], scaleW, scaleH)
                else:
                    _, dth = _axis_dtheta(imgs, tanks[:, 0], scaleW, scaleH, register=mo["reg"])
                sgn = np.array([ROT.get(int(a), 0) for a in acts])
                c, _n = _wincorr(dth, sgn, clean, N); corrs.append(c)
                tr = clean & np.isin(acts, [UP, DOWN]) & ~np.isnan(dth)
                if tr.sum() > 5:
                    ctrls.append(float(np.degrees(np.median(np.abs(dth[tr])))))
                rot = clean & np.isin(acts, [LEFT, RIGHT]) & ~np.isnan(dth)
                if rot.sum() > 5:
                    mags.append(float(np.degrees(np.median(np.abs(dth[rot])))))
            res[f"{src}/{mname}"] = dict(corr=float(np.nanmean(corrs)), corr_std=float(np.nanstd(corrs)),
                                         ctrl=float(np.mean(ctrls)) if ctrls else np.nan,
                                         rot_mag=float(np.mean(mags)) if mags else np.nan)
    L = ["=" * 100, "BUILD-2 STAGE-0 GATE — Δθ↔action in MIXED translation+rotation play (vs solo-rotation +0.55/+0.77)",
         f"single tank, decorrelated, window N={N}; per-episode mean±std; separation needs rotate|Δθ| ≫ translate-ctrl",
         "-" * 100]
    for k, d in res.items():
        sep = "OK" if (d["rot_mag"] > 2 * d["ctrl"]) else "no-sep"
        L.append(f"  {k:22s}: Δθ↔action {d['corr']:+.2f} ± {d['corr_std']:.2f}  | "
                 f"rotate |Δθ| {d['rot_mag']:5.1f}°/f  vs  translation-ctrl {d['ctrl']:5.1f}°/f  [{sep}]")
    # a mode passes only if corr≥0.40 AND rotation separates from translation (rot_mag ≫ ctrl)
    def passes(d):
        return d["corr"] >= 0.40 and d["rot_mag"] > 2 * d["ctrl"]
    winners = [k for k, d in res.items() if passes(d)]
    hold = len(winners) > 0
    native = any(k.startswith("in84") and passes(res[k]) for k in res)              # does it hold at NATIVE 5px?
    L.append("-" * 100)
    if native:
        L.append("  GATE: HOLDS at NATIVE 5px → build Stage-1 crossing mechanism (no foveation needed)")
    elif hold:
        L.append(f"  GATE: holds ONLY with foveation — {winners} pass; native 5px FAILS (motion-mask bbox too small to "
                 f"separate rotation from translation). Δθ-agency needs a FOVEATED translation-robust read → "
                 f"architecture decision (foveate a finer patch per track), NOT build the crossing on the 5px descriptor.")
    else:
        L.append("  GATE: DEGRADED at all reads/resolutions → orientation read not translation-robust; localize & stop.")
    L.append("=" * 100)
    print("\n".join(L))
    rd = os.path.join(os.path.dirname(HERE), "results"); os.makedirs(rd, exist_ok=True)
    np.savez(os.path.join(rd, "combat_orientation_agency.npz"), stage0=json.dumps(res), report="\n".join(L))
    print("saved results/combat_orientation_agency.npz")
    return res, hold


if __name__ == "__main__":
    stage0()
