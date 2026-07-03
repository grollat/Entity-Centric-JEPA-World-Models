"""Isolate the M2 pose read from tracking: at the ORACLE player position (hi-res), compare the moments principal
axis vs the barrel-vector heading vs true heading. Tells us which estimator to emit as o (and at what resolution)."""
from __future__ import annotations
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_P2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2")
sys.path.insert(0, _P2)
from sim import Renderer
from sim.combat import CombatCore, CombatConfig
from softcolor import render_soft
from train_proposer import _chan
from foveal import _moments, barrel_vec, _mask_bbox
import portability.combat_episodes as ce
W, H = 200.0, 240.0


def skew_dir(img, cx, cy, R):
    """3rd-central-moment barrel direction (the phase2 read): points toward the asymmetric mass (the barrel)."""
    Hh, Ww = img.shape
    x0, x1 = max(0, int(cx - R)), min(Ww, int(cx + R) + 1)
    y0, y1 = max(0, int(cy - R)), min(Hh, int(cy + R) + 1)
    sub = img[y0:y1, x0:x1].astype(np.float64)
    if sub.size < 4 or sub.sum() < 1e-6:
        return None
    ys, xs = np.mgrid[y0:y1, x0:x1]; w = sub / sub.sum()
    mx = (w * xs).sum(); my = (w * ys).sum(); dx, dy = xs - mx, ys - my
    r2 = dx * dx + dy * dy
    sx = (w * dx * r2).sum(); sy = (w * dy * r2).sum()
    return float(np.arctan2(sy, sx))


def _render(g, RES, src):
    if src == "soft":
        return render_soft(g, Renderer, h=RES, w=RES)               # returns RGB
    return Renderer(g, RES, RES, grayscale=True).render()            # native grayscale (H,W) — barrel prominent


def _intensity_mask(img, cx, cy, R, lo=0.5):
    """build-5 proto-object: connected component of bright (tank) pixels nearest (cx,cy) → masked patch + bbox."""
    from scipy import ndimage
    Hh, Ww = img.shape
    x0, x1 = max(0, int(cx - R)), min(Ww, int(cx + R) + 1)
    y0, y1 = max(0, int(cy - R)), min(Hh, int(cy + R) + 1)
    sub = img[y0:y1, x0:x1]
    lab, n = ndimage.label(sub > lo)
    if n == 0:
        return None
    # CC nearest the window centre
    best, bd = None, 1e9
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        d = np.hypot(xs.mean() - (cx - x0), ys.mean() - (cy - y0))
        if d < bd:
            bd, best = d, i
    masked = np.where(lab == best, sub, 0.0)
    return masked, x0, y0


def run(n_eps=20, base=29000, RES=168, R=16.0, src="soft"):
    err_b = []; err_m = []; err_s = []; n = 0
    for ep in range(n_eps):
        f, tanks, head, a, shells = ce.episode(base + ep, policy="aim")
        g = CombatCore(CombatConfig(opp_independent=True)); g.reset(base + ep)
        Lprev = None; prevL = None
        for t in range(len(a)):
            img = _render(g, RES, src)
            L = img.astype(np.float32).mean(-1) / 255.0 if img.ndim == 3 else img.astype(np.float32) / 255.0
            motion = np.abs(L - prevL) if prevL is not None else np.zeros_like(L); prevL = L
            g.step(int(a[t]))
            if t < 2 or t >= len(tanks):
                continue
            cx = tanks[t, 0, 0] / W * RES; cy = tanks[t, 0, 1] / H * RES        # oracle player px @RES
            bb = _mask_bbox(motion, cx, cy, R); ccx, ccy, Rb = bb if bb is not None else (cx, cy, R)
            th_true = head[t, 0]
            # intensity region-grow read (build-5): isolate tank pixels, then moments+skew on the masked patch
            im = _intensity_mask(L, cx, cy, R)
            if im is not None:
                msk, ox, oy = im; hh, ww = msk.shape
                mo2 = _moments(msk, ww / 2, hh / 2, max(hh, ww))
                ts2 = skew_dir(msk, ww / 2, hh / 2, max(hh, ww))
            else:
                mo2 = ts2 = None
            tb = barrel_vec(L, ccx, ccy, Rb); mo = mo2 if mo2 else _moments(L, ccx, ccy, Rb); ts = ts2 if ts2 else skew_dir(L, ccx, ccy, Rb)
            if tb is not None:
                d = (tb - th_true + np.pi) % (2 * np.pi) - np.pi; err_b.append(abs(np.degrees(d)))
            if mo is not None:
                d = (mo[0] - th_true + np.pi / 2) % np.pi - np.pi / 2; err_m.append(abs(np.degrees(d)))
            if ts is not None:
                d = (ts - th_true + np.pi) % (2 * np.pi) - np.pi; err_s.append(abs(np.degrees(d)))
            n += 1
    print(f"oracle pose read @{RES}px R={R} src={src} ({n} frames):")
    print(f"  BARREL-VEC heading err: median {np.median(err_b):.1f}°  (full-360)")
    print(f"  MOMENTS-AXIS err:       median {np.median(err_m):.1f}°  (mod-π)")
    print(f"  3rd-MOMENT SKEW err:    median {np.median(err_s):.1f}°  mean {np.mean(err_s):.1f}°  (full-360)")


if __name__ == "__main__":
    for src in ("soft", "gray"):
        for RES, R in [(168, 16.0), (252, 24.0)]:
            run(RES=RES, R=R, src=src)
        print("-" * 60)
