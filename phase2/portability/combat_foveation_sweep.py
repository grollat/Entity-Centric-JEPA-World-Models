"""
Combat build-2 STAGE-0b — resolution × estimator sweep (the A-vs-B decider). MEASURE ONLY.

Stage-0 showed the orientation-agency Δθ↔action cue needs the MOTION-MASK (isolate the tank from static walls
by what moves) + finer-than-5px (foveation): motion-mask recovers +0.64 @~12px but DIES at native 5px (rotation
Δθ 15.5° ≈ translation jitter 15.6°). Before adopting foveation, find the MINIMUM resolution AND best estimator
that gives clean rotation/translation separation in REALISTIC (mixed) play — and whether ANY estimator clears at
native 5px (⇒ no foveation). Foveation = render a finer patch at the tracked position (a separate channel; the
84×84 binder is untouched). All estimators motion-masked, pixels-only, game-general; eval-only truth.

    python -m portability.combat_foveation_sweep
"""
from __future__ import annotations
import os, sys, json
import numpy as np
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim import CombatCore, Renderer, LEFT, RIGHT, UP, DOWN
from sim.combat import CombatConfig
import portability.combat_episodes as ce
from portability.combat_rotation_observability import _moments, _barrel_vec
from portability.combat_orientation_agency import _wincorr, ROT

W, H, TANK = 200.0, 240.0, 12.0
HERE = os.path.dirname(os.path.abspath(__file__))
FACTORS = [1.0, 1.5, 2.0, 2.5, 3.0]            # ×84 render → tank ≈ 5×factor px
ESTS = ["moments", "barrel", "tstack"]


def multi_res_data(seed, factors):
    """real roam play; render the deterministic action replay at each foveation resolution (84·F square).
    Returns {F: frames}, true player centre (sim), actions, clean mask (enemy/shell out of the player window)."""
    f84, tanks, head, acts, shells = ce.episode(seed, decorrelate=True)
    g = CombatCore(CombatConfig(opp_independent=True)); g.reset(seed)
    rends = {F: Renderer(g, int(round(84 * F)), int(round(84 * F)), grayscale=True) for F in factors}
    frames = {F: [] for F in factors}
    for a in acts:
        for F in factors:
            frames[F].append(rends[F].render().copy())
        g.step(int(a))
    frames = {F: np.array(v, np.uint8) for F, v in frames.items()}
    clean = []
    for t in range(len(acts)):
        ok = abs(tanks[t, 1, 0] - tanks[t, 0, 0]) > 2 * TANK or abs(tanks[t, 1, 1] - tanks[t, 0, 1]) > 2 * TANK
        for (sx, sy, *_ ) in shells[t]:
            if abs(sx - tanks[t, 0, 0]) < 2 * TANK and abs(sy - tanks[t, 0, 1]) < 2 * TANK:
                ok = False
        clean.append(ok)
    return frames, tanks[:, 0], np.asarray(acts, int), np.asarray(clean, bool)


def _mask_bbox(imgs, t, cx, cy, R):
    """motion-mask the tank: frame-diff connected component nearest the tracked centre → (ccx, ccy, Rb) bbox."""
    diff = np.abs(imgs[t].astype(np.float64) - imgs[t - 1].astype(np.float64))
    if diff.max() < 1:
        return None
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
        return None
    ys, xs = best; pad = 2
    y0, y1 = max(0, ys.min() - pad), ys.max() + pad; x0, x1 = max(0, xs.min() - pad), xs.max() + pad
    return (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) / 2 + pad


def theta_seq(imgs, ctr, sW, sH, est, k=3):
    R = 1.6 * TANK / W * sW; th = np.full(len(imgs), np.nan)
    for t in range(1, len(imgs)):
        cx, cy = ctr[t, 0] / W * sW, ctr[t, 1] / H * sH
        bb = _mask_bbox(imgs, t, cx, cy, R)
        if bb is None:
            continue
        ccx, ccy, Rb = bb
        if est == "moments":
            mo = _moments(imgs[t].astype(np.float64), ccx, ccy, Rb); th[t] = mo[0] if mo else np.nan
        elif est == "barrel":
            bv = _barrel_vec(imgs[t].astype(np.float64), ccx, ccy, Rb); th[t] = bv if bv is not None else np.nan
        elif est == "tstack":                                            # k-frame motion-masked accumulation
            acc = np.zeros_like(imgs[t], np.float64)
            for s in range(max(1, t - k + 1), t + 1):
                d = np.abs(imgs[s].astype(np.float64) - imgs[s - 1].astype(np.float64))
                acc += imgs[s].astype(np.float64) * (d > max(8, np.percentile(d, 98)))
            mo = _moments(acc, ccx, ccy, Rb); th[t] = mo[0] if mo else np.nan
    period = np.pi if est in ("moments", "tstack") else 2 * np.pi
    good = ~np.isnan(th); out = np.full(len(imgs), np.nan)
    if good.sum() > 2:
        out[good] = np.unwrap(th[good], period=period)
    return np.concatenate([[0], np.diff(out)])


def run(n_eps=12, base=3000, N=15):
    cells = {}
    for F in FACTORS:
        for est in ESTS:
            cells[(F, est)] = dict(corr=[], rot=[], ctrl=[])
    for ep in range(n_eps):
        frames, ctr, acts, clean = multi_res_data(base + ep, FACTORS)
        if len(acts) < 30:
            continue
        sgn = np.array([ROT.get(int(a), 0) for a in acts])
        for F in FACTORS:
            sW = sH = int(round(84 * F)); imgs = frames[F]
            for est in ESTS:
                dth = theta_seq(imgs, ctr, sW, sH, est)
                c, _ = _wincorr(dth, sgn, clean, N); cells[(F, est)]["corr"].append(c)
                rot = clean & np.isin(acts, [LEFT, RIGHT]) & ~np.isnan(dth)
                tr = clean & np.isin(acts, [UP, DOWN]) & ~np.isnan(dth)
                if rot.sum() > 5:
                    cells[(F, est)]["rot"].append(float(np.degrees(np.median(np.abs(dth[rot])))))
                if tr.sum() > 5:
                    cells[(F, est)]["ctrl"].append(float(np.degrees(np.median(np.abs(dth[tr])))))
    # ---- table ----
    def agg(d):
        return dict(corr=float(np.nanmean(d["corr"])), rot=float(np.mean(d["rot"])) if d["rot"] else np.nan,
                    ctrl=float(np.mean(d["ctrl"])) if d["ctrl"] else np.nan)
    A = {k: agg(v) for k, v in cells.items()}

    def verdict(a):                                                       # clean / marginal / dead
        if not np.isfinite(a["corr"]) or not np.isfinite(a["ctrl"]):
            return "dead"
        sep = a["rot"] > 2 * a["ctrl"]
        if a["corr"] >= 0.5 and sep:
            return "CLEAN"
        if a["corr"] >= 0.35 and a["rot"] > 1.3 * a["ctrl"]:
            return "marg"
        return "dead"
    L = ["=" * 104, "COMBAT FOVEATION SWEEP — resolution × estimator (motion-masked, REALISTIC mixed play, window N=15)",
         "clean = Δθ↔action ≥ +0.50 AND rotate|Δθ| > 2×translation-control (the 5px-moments wall: 15.5° ≈ 15.6° = dead)",
         "-" * 104, f"  {'factor (tank px)':<18}" + "".join(f"{e:>26}" for e in ESTS)]
    for F in FACTORS:
        row = f"  {F:>4.1f}× (~{5*F:>4.1f}px)     "
        for est in ESTS:
            a = A[(F, est)]; row += f"  r{a['corr']:+.2f} {a['rot']:4.1f}/{a['ctrl']:4.1f}° {verdict(a):>5}"
        L.append(row)
    # minimum viable (resolution, estimator)
    viable = [(F, est) for F in FACTORS for est in ESTS if verdict(A[(F, est)]) == "CLEAN"]
    native_clean = [(F, est) for (F, est) in viable if F == 1.0]
    min_factor = min((F for F, _ in viable), default=None)
    L.append("-" * 104)
    if native_clean:
        rec = f"NATIVE 5px CLEAN via {native_clean} ⇒ NO FOVEATION — build the crossing mechanism at native resolution (best case)"
    elif min_factor is not None and min_factor <= 2.0:
        best = [(F, e) for (F, e) in viable if F == min_factor]
        rec = f"clean only at ≥{min_factor:.1f}× ⇒ ADOPT FOVEATION at the MINIMUM factor {min_factor:.1f}× via {best}, then build the crossing mechanism"
    elif min_factor is not None:
        rec = f"clean only at ≥{min_factor:.1f}× (heavy) ⇒ do NOT reflex-foveate: deeper agency route (action-history→trajectory-predictability) or Space Invaders pivot — flag for user"
    else:
        rec = "NO cell clean ⇒ orientation cue below floor at all tested resolutions ⇒ deeper agency route or Space Invaders pivot — flag for user"
    L.append(f"  RECOMMENDATION (pre-registered): {rec}")
    L.append("=" * 104)
    print("\n".join(L))
    rd = os.path.join(os.path.dirname(HERE), "results"); os.makedirs(rd, exist_ok=True)
    np.savez(os.path.join(rd, "combat_foveation_sweep.npz"),
             table=json.dumps({f"{F}|{e}": A[(F, e)] for F in FACTORS for e in ESTS}),
             viable=json.dumps(viable), min_factor=(min_factor if min_factor else -1), report="\n".join(L))
    print("saved results/combat_foveation_sweep.npz")
    return A, viable


if __name__ == "__main__":
    run()
