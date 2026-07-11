"""
Combat ROTATION PROBE (MEASURE ONLY — no seed/binder/agency/recipe change).

Question: at object scale, does the CURL (vorticity) of local optic flow track a tank's true angular
velocity above the translation/stationary noise floor? A rotating rigid body produces a flow field that is
near-pure curl localized to its body (the gun barrel sweeps tangentially); this is the MST/MSTd reading of
the Koenderink first-order flow decomposition (flow = translation + divergence + curl + shear). If curl
recovers ω at object scale, a generic pose-change channel + an action→curl agency fix follow; if not, the
blocker is motion-field RESOLUTION at object scale, banked with the evidence.

Method: dense Farnebäck flow (pixel space) at several render resolutions × temporal windows. Per entity,
over a body-sized support window centred on the tank, compute curl ω=∂vy/∂x−∂vx/∂y, divergence ∇·v, and
mean translation v̄. Score sign-accuracy + |ω| magnitude-R² vs the sim's TRUE angular velocity (EVAL-ONLY
target — orientation is NEVER fed in). Controls: a purely-translating tank must give curl≈0 (the decisive
confound: "curl just reads motion magnitude"); a stationary tank gives the noise floor. The curl operator is
generic — no tank template, no pixel-value masking.

    python -m portability.combat_rotation_probe
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim import CombatCore, Renderer
from sim.combat import CombatConfig
from portability.combat_episodes import load_episodes, TANKS

HERE = os.path.dirname(os.path.abspath(__file__))
W_SIM, H_SIM, TANK = 200.0, 240.0, 12.0
# (H, W, label, isotropic?) — model84 is what the binder actually sees (anisotropic sx≠sy); the iso scales
# are aspect-correct (sx=sy) "is the signal physically there" references at coarser→finer object scale.
SCALES = {"model84": (84, 84, "84²  anisotropic (model input)", False),
          "iso120":  (120, 100, "120×100  isotropic ~6px tank", True),
          "iso240":  (240, 200, "240×200  isotropic ~12px tank", True)}
WINDOWS = [1, 2, 4]                       # temporal integration: average this many consecutive per-step flows


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def render_scales(seed, acts, decorrelate=True):
    """Replay the (deterministic) action sequence, rendering each frame at every scale + the matching state."""
    g = CombatCore(CombatConfig(opp_independent=True) if decorrelate else None); g.reset(int(seed))
    rs = {k: Renderer(g, v[0], v[1], grayscale=True) for k, v in SCALES.items()}
    frames = {k: [] for k in SCALES}; tanks = []; head = []
    for a in acts:
        for k in SCALES:
            frames[k].append(rs[k].render().copy())
        ent = {e.name: e for e in g.info()["entities"]}
        tanks.append([[ent[n].x, ent[n].y] for n in TANKS]); head.append([ent[n].heading for n in TANKS])
        g.step(int(a))
    return ({k: np.asarray(v, np.uint8) for k, v in frames.items()},
            np.asarray(tanks, np.float32), np.asarray(head, np.float32))


def farneback(frames):
    """per-step dense flow (T-1, H, W, 2) = (vx, vy), pixel units. winsize 9 suits a small object."""
    out = []
    for t in range(len(frames) - 1):
        out.append(cv2.calcOpticalFlowFarneback(frames[t], frames[t + 1], None,
                                                 0.5, 3, 9, 3, 5, 1.2, 0))
    return np.asarray(out, np.float32)


def decomp(flow, cx, cy, R):
    """first-order flow decomposition over a body-sized window: curl (∂vy/∂x−∂vx/∂y), divergence
    (∂vx/∂x+∂vy/∂y), mean translation v̄, and the count of moving samples (object-scale honesty)."""
    Hh, Ww, _ = flow.shape
    x0, x1 = max(0, int(cx - R)), min(Ww, int(cx + R) + 1)
    y0, y1 = max(0, int(cy - R)), min(Hh, int(cy + R) + 1)
    fp = flow[y0:y1, x0:x1]
    if fp.shape[0] < 3 or fp.shape[1] < 3:
        return 0.0, 0.0, np.zeros(2), 0
    vx, vy = fp[..., 0], fp[..., 1]
    curl = float((np.gradient(vy, axis=1) - np.gradient(vx, axis=0)).mean())     # axis1=x, axis0=y
    div = float((np.gradient(vx, axis=1) + np.gradient(vy, axis=0)).mean())
    trans = np.array([vx.mean(), vy.mean()])
    nsamp = int((np.hypot(vx, vy) > 0.2).sum())
    return curl, div, trans, nsamp


def run(n_eps=14, base=900, decorrelate=True):
    eps = load_episodes(n_eps, base, decorrelate=decorrelate)          # gives the deterministic action sequence
    # accumulate per (scale, window): per-frame per-entity curl/div/|trans|, true |dθ|, signed dθ, |dpos|
    nsamp_by_scale = {k: [] for k in SCALES}
    REC = {(k, w): dict(curl=[], div=[], tr=[], dth=[], adth=[], dpos=[], ent=[]) for k in SCALES for w in WINDOWS}
    # action→curl / action→displacement preview (PLAYER only)
    A_oh, A_curl, A_disp = [], [], []
    for i, (_f84, _tk, _hd, acts, _sh) in enumerate(eps):
        seed = base + i
        if len(acts) < 12:
            continue
        frames, tanks, head = render_scales(seed, acts, decorrelate)
        T = len(tanks)
        dpos = np.linalg.norm(np.diff(tanks, axis=0), axis=-1)                     # (T-1, 2) sim units
        dth = _wrap(np.diff(head, axis=0))                                         # (T-1, 2) signed rad
        for k, (Hh, Ww, _lab, _iso) in SCALES.items():
            flow = farneback(frames[k])                                            # (T-1,H,W,2)
            sx, sy = Ww / W_SIM, Hh / H_SIM
            R = 1.4 * TANK * (sx + sy) / 2.0                                       # body+barrel radius, px
            curl = np.zeros((T - 1, 2)); div = np.zeros((T - 1, 2)); trm = np.zeros((T - 1, 2))
            for t in range(T - 1):
                for e in range(2):
                    cx = tanks[t, e, 0] * sx; cy = tanks[t, e, 1] * sy
                    c, d, tr, ns = decomp(flow[t], cx, cy, R)
                    curl[t, e] = c; div[t, e] = d; trm[t, e] = np.linalg.norm(tr)
                    if dpos[t, e] > 0.5 or abs(dth[t, e]) > 0.05:
                        nsamp_by_scale[k].append(ns)
            for w in WINDOWS:
                # window-average per-step quantities (raise SNR); align targets to the same window
                def mavg(a):
                    if w == 1:
                        return a
                    ker = np.ones(w) / w
                    return np.stack([np.convolve(a[:, e], ker, mode="valid") for e in range(a.shape[1])], 1)
                cu, dv, tt = mavg(curl), mavg(div), mavg(trm)
                ad = mavg(np.abs(dth)); sd = mavg(dth); dp = mavg(dpos)
                r = REC[(k, w)]
                for e in range(2):
                    r["curl"] += list(cu[:, e]); r["div"] += list(dv[:, e]); r["tr"] += list(tt[:, e])
                    r["adth"] += list(ad[:, e]); r["dth"] += list(sd[:, e]); r["dpos"] += list(dp[:, e])
                    r["ent"] += [e] * len(cu)
            if k == "model84":           # preview at the scale the model sees
                oh = np.eye(6, dtype=np.float32)[np.asarray(acts[:T - 1], int)]
                A_oh.append(oh); A_curl.append(curl[:, 0]); A_disp.append(tanks[1:, 0] - tanks[:-1, 0])
    for k in REC:
        for f in REC[k]:
            REC[k][f] = np.asarray(REC[k][f], np.float32)
    return REC, nsamp_by_scale, (np.concatenate(A_oh), np.concatenate(A_curl), np.concatenate(A_disp))


def _r2_onehot(oh, y):
    """R² of regressing y (…,d) on the centred action one-hot (chance-corrected via centring)."""
    y = np.atleast_2d(y.T).T if y.ndim == 1 else y
    X = oh - oh.mean(0, keepdims=True); Y = y - y.mean(0, keepdims=True)
    tot = (Y ** 2).sum() + 1e-9
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return float(1 - ((Y - X @ coef) ** 2).sum() / tot)


def score(REC, nsamp_by_scale, prev):
    lines = []
    lines.append("=" * 100)
    lines.append("COMBAT ROTATION PROBE — curl-of-local-flow vs TRUE angular velocity (eval-only target)")
    lines.append("decorrelated play; per-entity; controls = translating-only & stationary curl (the noise floor)")
    lines.append("-" * 100)
    lines.append(f"  {'scale × win':<26}{'entity':<10}{'sign-acc':>9}{'|curl|~|ω| r':>13}{'rot curl':>10}"
                 f"{'TRANS-ctl':>11}{'STILL-ctl':>11}{'div(rot)':>10}")
    out = {}
    for (k, w), r in REC.items():
        rot = (r["adth"] > 0.05)
        trans_only = (r["dpos"] > 0.5) & (r["adth"] < 0.02)
        still = (r["dpos"] < 0.3) & (r["adth"] < 0.02)
        if rot.sum() < 20:
            continue
        # global sign convention (one bit) from pooled rotating frames
        rr = np.corrcoef(r["curl"][rot], r["dth"][rot])[0, 1]
        s = np.sign(rr) if np.isfinite(rr) else 1.0
        for e in (0, 1):
            m = rot & (r["ent"] == e)
            to = trans_only & (r["ent"] == e); st = still & (r["ent"] == e)
            if m.sum() < 10:
                continue
            sign_acc = float(np.mean(np.sign(r["curl"][m]) == np.sign(s * r["dth"][m])))
            mag_r = float(np.corrcoef(np.abs(r["curl"][m]), r["adth"][m])[0, 1]) if m.sum() > 2 else np.nan
            rot_curl = float(np.median(np.abs(r["curl"][m])))
            tctl = float(np.median(np.abs(r["curl"][to]))) if to.sum() > 3 else np.nan
            sctl = float(np.median(np.abs(r["curl"][st]))) if st.sum() > 3 else np.nan
            divrot = float(np.median(np.abs(r["div"][m])))
            nm = TANKS[e]
            lines.append(f"  {k+' w'+str(w):<26}{nm:<10}{sign_acc:>8.0%}{mag_r:>13.2f}{rot_curl:>10.3f}"
                         f"{tctl:>11.3f}{sctl:>11.3f}{divrot:>10.3f}")
            out[f"{k}|w{w}|{nm}"] = dict(sign_acc=sign_acc, mag_r=mag_r, rot_curl=rot_curl,
                                         trans_ctl=tctl, still_ctl=sctl, div_rot=divrot,
                                         n_rot=int(m.sum()), n_trans=int(to.sum()), n_still=int(st.sum()))
        lines.append("")
    lines.append("-" * 100)
    lines.append("  object-scale honesty — moving-flow samples in the tank window (median):")
    for k in SCALES:
        v = nsamp_by_scale[k]
        lines.append(f"    {k:<10}{SCALES[k][2]:<34} median {int(np.median(v)) if v else 0} samples")
    # action→curl vs action→displacement preview (player), at model scale
    oh, acurl, adisp = prev
    r2_curl = _r2_onehot(oh, acurl); r2_disp = _r2_onehot(oh, adisp)
    lines.append("-" * 100)
    lines.append(f"  AGENCY PREVIEW (player, model84): action→CURL R² = {r2_curl:.3f}   "
                 f"vs   action→DISPLACEMENT R² = {r2_disp:.3f}")
    lines.append(f"    (effector ID currently ~56% on displacement alone; curl R² > disp R² ⇒ action→curl "
                 f"would lift the effector off the floor)")
    lines.append("=" * 100)
    print("\n".join(lines))
    return out, r2_curl, r2_disp, lines


if __name__ == "__main__":
    REC, nsamp, prev = run()
    out, r2c, r2d, lines = score(REC, nsamp, prev)
    os.makedirs(os.path.join(os.path.dirname(HERE), "results"), exist_ok=True)
    np.savez(os.path.join(os.path.dirname(HERE), "results", "combat_rotation_probe.npz"),
             summary=json.dumps(out), r2_action_curl=r2c, r2_action_disp=r2d,
             report="\n".join(lines))
    print("saved results/combat_rotation_probe.npz")
