"""
M2 — foveal pose head (R4): high-res patch at each detection p → orientation o = [cos2θ, sin2θ] (the mod-π axis
tensor) + an elongation/confidence. Ports the PROVEN proto-object machinery from phase2 builds 5-7 (the read that
got barrel-vec to 2°): MOTION-MASK the figure (frame-diff CC nearest the detection → isolate the tank from the
static maze walls) then take the intensity-weighted SECOND-MOMENT tensor on the current-frame luminance in that
window. o=∅ (zeros, valid=False) where the region is isotropic (elongation≈1 — no observable orientation, e.g. a
point-like shell or an axis-aligned blob). Self-supervised, no oracle, pixels-only — feeds the structured slot as
the R4 pose field, kept OUT of the binder's grayscale geometry latent (the V2 disentanglement).

The o-tensor is mod-π by construction (a bar at θ and θ+π look identical) — exactly the right invariance for a
shape axis; full-360 heading (barrel direction) is `barrel_vec`, used by the planner, not needed for V1/V2 pose.
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage


def _mask_bbox(motion, cx, cy, R):
    """isolate the moving figure: connected-component on the motion channel nearest (cx,cy) → (ccx,ccy,Rb).
    motion : array (H,W) float — motion/frame-diff magnitude map; thresholded at max(0.03, 98th pct) then labelled.
    cx, cy : float — detection centre in pixels; the component whose centroid is nearest (cx,cy) is chosen.
    R : float — search radius scale in px; candidate components must lie within 1.5·R of (cx,cy).
    returns : (ccx, ccy, Rb) or None — bbox-centre x,y and half-extent+2px pad of the nearest moving CC; None if none."""
    thr = max(0.03, np.percentile(motion, 98))
    lab, n = ndimage.label(motion > thr)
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
    return (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, max(xs.max() - xs.min(), ys.max() - ys.min()) / 2 + pad


def _moments(img, cx, cy, R):
    """intensity-weighted 2nd-moment tensor in a ±R window → (θ_axis mod π, elongation e=√(λ1/λ0)).
    img : array (H,W) float — luminance/intensity image the moments are read from.
    cx, cy : float — window centre in pixels; a ±R box around it is cropped (clipped to bounds).
    R : float — half-window size in pixels.
    returns : (θ, e) or None — θ principal-axis angle (rad, mod π) from atan2 of the largest eigenvector;
              e = √(λ1/λ0) elongation (≥1). None if the crop is empty or has ~zero mass."""
    H, Wd = img.shape
    x0, x1 = max(0, int(cx - R)), min(Wd, int(cx + R) + 1)
    y0, y1 = max(0, int(cy - R)), min(H, int(cy + R) + 1)
    sub = img[y0:y1, x0:x1].astype(np.float64)
    if sub.size < 4 or sub.sum() < 1e-6:
        return None
    ys, xs = np.mgrid[y0:y1, x0:x1]; w = sub / sub.sum()
    mx = (w * xs).sum(); my = (w * ys).sum()
    dx, dy = xs - mx, ys - my
    cxx = (w * dx * dx).sum(); cyy = (w * dy * dy).sum(); cxy = (w * dx * dy).sum()
    val, vec = np.linalg.eigh(np.array([[cxx, cxy], [cxy, cyy]]))
    v1 = vec[:, 1]
    return float(np.arctan2(v1[1], v1[0])), float(np.sqrt((val[1] + 1e-9) / (val[0] + 1e-9)))


def skew_dir(img, cx, cy, R):
    """3rd-central-moment barrel direction (the proven phase2 read, 1.1° @oracle): the asymmetry of the masked
    figure points toward the barrel → FULL-360 heading. Needs the figure ISOLATED (intensity region-grow) first.
    img : array (H,W) float — masked/isolated figure intensity (background zeroed) to read skew from.
    cx, cy : float — window centre in pixels; a ±R box around it is cropped.
    R : float — half-window size in pixels.
    returns : float or None — heading θ∈(-π,π] pointing toward the r²-weighted skew (barrel) direction; None if crop empty."""
    H, Wd = img.shape
    x0, x1 = max(0, int(cx - R)), min(Wd, int(cx + R) + 1)
    y0, y1 = max(0, int(cy - R)), min(H, int(cy + R) + 1)
    sub = img[y0:y1, x0:x1].astype(np.float64)
    if sub.size < 4 or sub.sum() < 1e-6:
        return None
    ys, xs = np.mgrid[y0:y1, x0:x1]; w = sub / sub.sum()
    mx = (w * xs).sum(); my = (w * ys).sum(); dx, dy = xs - mx, ys - my
    r2 = dx * dx + dy * dy
    return float(np.arctan2((w * dy * r2).sum(), (w * dx * r2).sum()))


def _region_grow(gray, cx, cy, R, lo=0.5):
    """build-5 proto-object: connected component of bright (tank, val≈200/255) pixels nearest (cx,cy), within ±R.
    Isolates the WHOLE figure (hull+barrel) from the darker maze walls → clean moments. Returns (masked_patch,
    elongation) or None. Works for a STATIONARY aiming tank (no motion needed — the build-5 advance over frame-diff).
    gray : array (H,W) float — native grayscale in [0,1]; thresholded at > lo and connected-component labelled.
    cx, cy : float — detection centre in pixels; component whose centroid is nearest is selected.
    R : float — half-window size in pixels around (cx,cy) to crop before labelling.
    lo : float — brightness threshold in [0,1] for figure pixels (default 0.5).
    returns : (masked, e, gx, gy) or None — masked the crop with only the chosen CC kept (float, others 0);
              e=√(λ1/λ0) elongation; gx,gy the CC centroid in FULL-FRAME pixel coords. None if no CC or <4 px."""
    H, Wd = gray.shape
    x0, x1 = max(0, int(cx - R)), min(Wd, int(cx + R) + 1)
    y0, y1 = max(0, int(cy - R)), min(H, int(cy + R) + 1)
    sub = gray[y0:y1, x0:x1]
    lab, n = ndimage.label(sub > lo)
    if n == 0:
        return None
    best, bd = None, 1e9
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        d = np.hypot(xs.mean() - (cx - x0), ys.mean() - (cy - y0))
        if d < bd:
            bd, best = d, i
    masked = np.where(lab == best, sub, 0.0).astype(np.float64)
    ys, xs = np.where(lab == best)
    if len(xs) < 4:
        return None
    mx, my = xs.mean(), ys.mean(); cxx = ((xs - mx) ** 2).mean(); cyy = ((ys - my) ** 2).mean(); cxy = ((xs - mx) * (ys - my)).mean()
    val = np.linalg.eigvalsh(np.array([[cxx, cxy], [cxy, cyy]]))
    # full-frame centroid (build-5: the STABLE tank centre, vs the proposer keypoint that orbits the barrel)
    return masked, float(np.sqrt((val[1] + 1e-9) / (val[0] + 1e-9))), x0 + mx, y0 + my


def barrel_vec(img, cx, cy, R):
    """full-360 heading: centroid → farthest-intensity-mass (the barrel tip). Returns θ∈(-π,π] or None.
    img : array (H,W) float — intensity image containing the figure.
    cx, cy : float — window centre in pixels; a ±R box around it is cropped.
    R : float — half-window size in pixels.
    returns : float or None — heading θ∈(-π,π] from the centroid toward the radius-weighted intensity mass; None if empty."""
    H, Wd = img.shape
    x0, x1 = max(0, int(cx - R)), min(Wd, int(cx + R) + 1)
    y0, y1 = max(0, int(cy - R)), min(H, int(cy + R) + 1)
    sub = img[y0:y1, x0:x1].astype(np.float64)
    if sub.size < 4 or sub.sum() < 1e-6:
        return None
    ys, xs = np.mgrid[y0:y1, x0:x1]; w = sub / sub.sum()
    mx = (w * xs).sum(); my = (w * ys).sum()
    wr = sub * np.hypot(xs - mx, ys - my)
    if wr.sum() < 1e-6:
        return None
    fx = (wr * xs).sum() / wr.sum(); fy = (wr * ys).sum() / wr.sum()
    return float(np.arctan2(fy - my, fx - mx))


class FovealPose:
    """M2 pose read (the proven phase2 proto-object read): foveal patch on a HI-RES NATIVE-GRAYSCALE frame →
    intensity region-grow (isolate the tank from walls) → 3rd-moment skew = FULL-360 heading. Emits o=[cosθ,sinθ].
    o=∅ (valid=False) where no figure or near-isotropic (e<e_min — a point-like shell has no observable heading).
    R in `res`-px units (tank ≈12 world-px ≈10px @168; window 1.6×≈16px)."""
    def __init__(self, R=16.0, e_min=1.20, res=168):
        """R : float — foveal half-window radius in `res`-px units (tank≈10px @168 ⇒ window 1.6×≈16px).
        e_min : float — minimum elongation √(λ1/λ0) to emit a heading; below it the region is deemed isotropic (o=∅).
        res : int — side length of the native hi-res grayscale frame `read` expects (pos_norm maps [-1,1]→[0,res])."""
        self.R = R; self.e_min = e_min; self.res = res

    def read(self, gray, pos_norm):
        """gray: (res,res) NATIVE grayscale in [0,1].  pos_norm: (K,2) in [-1,1].
        → o (K,2)=[cosθ,sinθ], valid (K,), and ctr (K,2) the STABILIZED region-grow centroid in [-1,1].
        gray : array (res,res) float — native hi-res grayscale in [0,1]; the frame each detection is fovea'd on.
        pos_norm : array (K,2) float — K detection positions in [-1,1] normalized coords (mapped to [0,res] pixels).
        returns : (o, valid, ctr) — o (K,2) float32 heading unit vector [cosθ,sinθ] (zeros where invalid);
                  valid (K,) bool True where a figure with elongation≥e_min gave a heading;
                  ctr (K,2) float32 region-grow centroid in [-1,1] (falls back to pos_norm where invalid)."""
        K = len(pos_norm); o = np.zeros((K, 2), np.float32); valid = np.zeros(K, bool); ctr = np.array(pos_norm, np.float32).copy()
        for k in range(K):
            cx = (pos_norm[k, 0] + 1) / 2 * self.res; cy = (pos_norm[k, 1] + 1) / 2 * self.res
            rg = _region_grow(gray, cx, cy, self.R)
            if rg is None or rg[1] < self.e_min:
                continue
            msk, _, fcx, fcy = rg; hh, ww = msk.shape
            ctr[k] = [fcx / self.res * 2 - 1, fcy / self.res * 2 - 1]
            th = skew_dir(msk, ww / 2, hh / 2, max(hh, ww))
            if th is not None:
                o[k] = [np.cos(th), np.sin(th)]; valid[k] = True
        return o, valid, ctr
