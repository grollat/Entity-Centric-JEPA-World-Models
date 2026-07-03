"""
Combat ROTATION-OBSERVABILITY precheck (MEASURE ONLY — no architecture, no retrain, no identity work).

Is tank ORIENTATION θ (and Δθ) recoverable at sprite resolution by a GAME-GENERAL mechanism? If yes, the
agency cue becomes rotate-action ↔ Δθ (action-class-matched) and identity-through-crossing is solvable
in-thesis; if not, the blocker is sensor resolution, not identity architecture. Two estimators, swept over
source resolution:
  A — shape moments: intensity/activation-weighted 2×2 covariance → principal-axis angle θ (mod π) and
      elongation e=√(λ1/λ2) (the anisotropy/confidence signal). Plus the 3rd-moment SKEW vector (points to
      the heavier tail = the barrel) → θ_skew, which resolves the 180° axis ambiguity.
  B — part-keypoint geometry: θ from (centroid → farthest-intensity-mass extremum) — the barrel vector,
      game-general, stable on a near-isotropic blob where A's axis is noise.
Ground truth (true heading + action stream) is EVAL-ONLY for scoring, never fed to the mechanism. Solo,
decorrelated rotation data (single tank; frames where the enemy/shell intrude on the window are excluded).

    python -m portability.combat_rotation_observability
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from jepa.models import EntityJEPA
from jepa.train import get_device
from sim import CombatCore, Renderer, NOOP, FIRE, UP, DOWN, LEFT, RIGHT
from sim.combat import CombatConfig
from portability.adaptive_layer import _maps, BASE, STACK

W, H, TANK = 200.0, 240.0, 12.0
HERE = os.path.dirname(os.path.abspath(__file__))


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ---------------------------------------------------------------- solo rotation data
def solo_episode(seed, n=260):
    """single tank driven by a PURE-ROTATION policy (long L/R runs both directions, occasional translation,
    no fire). Enemy roams the far third; frames where enemy/shell intrude the player window are flagged."""
    g = CombatCore(CombatConfig(opp_independent=True)); g.reset(int(seed)); rng = np.random.default_rng(seed)
    rhi = Renderer(g, 240, 200, grayscale=True); rlo = Renderer(g, 84, 84, grayscale=True)
    hi, lo, ctr, th, act, clean = [], [], [], [], [], []
    run = 0; cur = LEFT
    for t in range(n):
        hi.append(rhi.render().copy()); lo.append(rlo.render().copy())
        ctr.append([g.px, g.py]); th.append(g.pth)
        if run <= 0:
            x = rng.random()
            if x < 0.7:   cur = rng.choice([LEFT, RIGHT]); run = int(rng.integers(4, 16))   # rotation run
            elif x < 0.9: cur = rng.choice([UP, DOWN]);   run = int(rng.integers(2, 6))     # translation run
            else:         cur = NOOP; run = int(rng.integers(1, 4))
        a = cur; run -= 1; act.append(a)
        # clean = enemy and every shell outside a margin of the player (so the window is single-object)
        margin = 2.0 * TANK
        ok = abs(g.ex - g.px) > margin or abs(g.ey - g.py) > margin
        for sh in g.shells:
            if abs(sh["x"] - g.px) < margin and abs(sh["y"] - g.py) < margin:
                ok = False
        clean.append(ok)
        g.step(int(a))
    return (np.array(hi, np.uint8), np.array(lo, np.uint8), np.array(ctr, np.float32),
            np.array(th, np.float32), np.array(act, np.int64), np.array(clean, bool))


# ---------------------------------------------------------------- orientation estimators
def _moments(img2d, cx, cy, R):
    """θ (principal axis, mod π), e (elongation), θ_skew (barrel via 3rd moment) at (cx,cy) px, window ±R."""
    Hh, Ww = img2d.shape
    x0, x1 = max(0, int(cx - R)), min(Ww, int(cx + R) + 1)
    y0, y1 = max(0, int(cy - R)), min(Hh, int(cy + R) + 1)
    sub = img2d[y0:y1, x0:x1].astype(np.float64)
    if sub.sum() < 1e-6 or sub.shape[0] < 3 or sub.shape[1] < 3:
        return None
    ys, xs = np.mgrid[y0:y1, x0:x1]; w = sub / sub.sum()
    mx = (w * xs).sum(); my = (w * ys).sum()
    dx, dy = xs - mx, ys - my
    cxx = (w * dx * dx).sum(); cyy = (w * dy * dy).sum(); cxy = (w * dx * dy).sum()
    val, vec = np.linalg.eigh(np.array([[cxx, cxy], [cxy, cyy]]))           # ascending
    v1 = vec[:, 1]; theta = np.arctan2(v1[1], v1[0])
    e = float(np.sqrt((val[1] + 1e-9) / (val[0] + 1e-9)))
    r2 = dx * dx + dy * dy
    sx = (w * dx * r2).sum(); sy = (w * dy * r2).sum(); theta_sk = np.arctan2(sy, sx)
    return float(theta), e, float(theta_sk)


def _barrel_vec(img2d, cx, cy, R):
    """Estimator B: angle from window-centroid to the farthest high-intensity mass (the barrel tip)."""
    Hh, Ww = img2d.shape
    x0, x1 = max(0, int(cx - R)), min(Ww, int(cx + R) + 1)
    y0, y1 = max(0, int(cy - R)), min(Hh, int(cy + R) + 1)
    sub = img2d[y0:y1, x0:x1].astype(np.float64)
    if sub.sum() < 1e-6:
        return None
    ys, xs = np.mgrid[y0:y1, x0:x1]; w = sub / sub.sum()
    mx = (w * xs).sum(); my = (w * ys).sum()
    r = np.hypot(xs - mx, ys - my); wr = sub * r                            # intensity × farness
    if wr.sum() < 1e-9:
        return None
    fx = (wr * xs).sum() / wr.sum(); fy = (wr * ys).sum() / wr.sum()        # farness-weighted centroid
    return float(np.arctan2(fy - my, fx - mx))


def _circ_err(est, true, mod=np.pi):
    d = np.abs((est - true + mod / 2) % mod - mod / 2)
    return d


# ---------------------------------------------------------------- the measurement
def run(n_eps=8, base=2000):
    dev = get_device()
    m = EntityJEPA(num_slots=5, d_slot=32, num_actions=4, in_frames=STACK, use_decoder=True, pred_window=2,
                   conditional=True, n_dynamic=2, motion_content=True).to(dev)
    m.load_state_dict(torch.load(BASE, map_location=dev)["model"], strict=False); m.eval()

    # accumulate per source: lists of (theta_axis, e, theta_skew, theta_B, true_heading, action, clean)
    SRC = ["hi200", "in84", "phi1"]
    rec = {s: dict(thA=[], e=[], thSk=[], thB=[], tru=[], act=[], clean=[]) for s in SRC}
    for ep in range(n_eps):
        hi, lo, ctr, th, act, clean = solo_episode(base + ep)
        # φ1 map for the whole episode (stack the 84 frame ×STACK)
        with torch.no_grad():
            x = torch.from_numpy(np.stack([lo.astype(np.float32) / 255.0] * STACK, 1)).to(dev)  # (T,STACK,84,84)
            phi1 = torch.cat([_maps(m, x[i:i+64])["phi1"] for i in range(0, len(x), 64)]).cpu().numpy()
        h1h, h1w = phi1.shape[2], phi1.shape[3]
        phi1map = np.abs(phi1).mean(1)                                       # (T,h1,h1) channel-pooled energy
        for t in range(len(lo)):
            cx_s, cy_s = ctr[t, 0], ctr[t, 1]
            for s in SRC:
                if s == "hi200":
                    img = hi[t].astype(np.float64); cx, cy = cx_s / W * 200, cy_s / H * 240; R = 1.6 * TANK / W * 200
                elif s == "in84":
                    img = lo[t].astype(np.float64); cx, cy = cx_s / W * 84, cy_s / H * 84; R = 1.6 * TANK / W * 84
                else:
                    img = phi1map[t]; cx, cy = cx_s / W * h1w, cy_s / H * h1h; R = max(3, 1.6 * TANK / W * h1w)
                mo = _moments(img, cx, cy, R); bv = _barrel_vec(img, cx, cy, R)
                if mo is None:
                    continue
                rec[s]["thA"].append(mo[0]); rec[s]["e"].append(mo[1]); rec[s]["thSk"].append(mo[2])
                rec[s]["thB"].append(bv if bv is not None else np.nan)
                rec[s]["tru"].append(th[t]); rec[s]["act"].append(act[t]); rec[s]["clean"].append(clean[t])
    # ----- score -----
    L = ["=" * 100, "COMBAT ROTATION-OBSERVABILITY — is θ recoverable at sprite resolution? (game-general, eval-only truth)",
         f"solo rotation data, {n_eps} eps; tank ~5px@84 / ~12px@200; angles in degrees", "-" * 100]
    out = {}
    rot_acts = {LEFT: -1, RIGHT: +1}
    for s in SRC:
        d = {k: np.array(v) for k, v in rec[s].items()}
        cl = d["clean"] & np.isfinite(d["thB"]) if len(d["clean"]) else np.array([], bool)
        if cl.sum() < 20:
            L.append(f"  {s}: too few clean frames ({cl.sum()})"); continue
        tru = d["tru"][cl]
        # M1 orientation accuracy (axis mod180 for A/skew; full 360 for skew & B which resolve sign)
        errA = np.degrees(_circ_err(d["thA"][cl], tru, np.pi))            # axis (mod 180)
        errSk = np.degrees(_circ_err(d["thSk"][cl], tru, 2 * np.pi))      # barrel (full 360)
        errB = np.degrees(_circ_err(d["thB"][cl], tru, 2 * np.pi))
        # M2 anisotropy
        e = d["e"][cl]; usable = float(np.mean(e > 1.3))
        # M3 Δθ vs rotate-action stream (windowed), using the best sign-resolving estimator (skew)
        # build per-frame signed rotate command and Δθ over the clean+contiguous sequence
        sgn = np.array([rot_acts.get(int(a), 0) for a in d["act"]])
        # use skew θ unwrapped for Δθ (sign-resolved); compute on ALL frames then mask clean pairs
        thu = np.unwrap(d["thSk"])
        dth = np.concatenate([[0], np.diff(thu)])
        pair_clean = d["clean"].copy(); pair_clean[1:] &= d["clean"][:-1]
        m3 = {}
        for N in (5, 15, 30):
            ker = np.ones(N)
            sw = np.convolve(dth * pair_clean, ker, "same"); aw = np.convolve(sgn * pair_clean, ker, "same")
            mexec = pair_clean & (np.abs(aw) > 0)
            if mexec.sum() > 5:
                m3[N] = float(np.corrcoef(sw[mexec], aw[mexec])[0, 1])
            else:
                m3[N] = float("nan")
        # M3 control: |Δθ| on translation-only (UP/DOWN) clean frames — should be ~ rotation noise floor
        trans = pair_clean & np.isin(d["act"], [UP, DOWN])
        ctrl = float(np.degrees(np.median(np.abs(dth[trans])))) if trans.sum() > 5 else float("nan")
        # M4 separation: corr(Δθ, true rotate) vs corr(Δθ, shuffled rotate), window 15
        N = 15; ker = np.ones(N)
        sw = np.convolve(dth * pair_clean, ker, "same")
        rng = np.random.default_rng(0); sh = sgn.copy(); rng.shuffle(sh)
        aw = np.convolve(sgn * pair_clean, ker, "same"); awsh = np.convolve(sh * pair_clean, ker, "same")
        mm = pair_clean & (np.abs(aw) > 0)
        c_true = float(np.corrcoef(sw[mm], aw[mm])[0, 1]) if mm.sum() > 5 else np.nan
        c_sh = float(np.corrcoef(sw[mm], awsh[mm])[0, 1]) if mm.sum() > 5 else np.nan
        L.append(f"  [{s}]  M1 circ-RMSE: axisA {np.sqrt((errA**2).mean()):5.1f}°(mod180) | "
                 f"skew {np.sqrt((errSk**2).mean()):5.1f}° | barrelB {np.sqrt((errB**2).mean()):5.1f}°")
        L.append(f"        M2 anisotropy e: median {np.median(e):.2f}, frac e>1.3 = {usable:.0%}  "
                 f"(e≈1 ⇒ θ undefined by construction)")
        L.append(f"        M3 Δθ↔rotate-action corr (skew): N5 {m3[5]:+.2f} N15 {m3[15]:+.2f} N30 {m3[30]:+.2f} | "
                 f"control |Δθ| on translation {ctrl:.1f}°/frame")
        L.append(f"        M4 separation: corr(true) {c_true:+.2f} vs corr(shuffled) {c_sh:+.2f}  "
                 f"gap {c_true - c_sh:+.2f}")
        out[s] = dict(rmse_axis=float(np.sqrt((errA**2).mean())), rmse_skew=float(np.sqrt((errSk**2).mean())),
                      rmse_barrel=float(np.sqrt((errB**2).mean())), e_med=float(np.median(e)), frac_aniso=usable,
                      m3=m3, m3_control=ctrl, m4_true=c_true, m4_shuffled=c_sh, n_clean=int(cl.sum()))
    L.append("=" * 100)
    print("\n".join(L))
    rd = os.path.join(os.path.dirname(HERE), "results"); os.makedirs(rd, exist_ok=True)
    np.savez(os.path.join(rd, "combat_rotation_observability.npz"), summary=json.dumps(out), report="\n".join(L))
    print("saved results/combat_rotation_observability.npz")
    return out


if __name__ == "__main__":
    run()
