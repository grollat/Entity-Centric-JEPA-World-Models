"""M2 pose read: intensity-weighted 2nd-moment orientation on a foveal crop (the world model's efference/ori cue)."""
from __future__ import annotations
import numpy as np


def moments(img, cx, cy, R):
    """Intensity-weighted 2nd-moment tensor in a ±R window around (cx,cy) → (θ, e).
    img : (H,W) float intensity image.  cx,cy : window centre (px).  R : half-window (px).
    returns (θ, e) or None — θ principal-axis angle (rad, mod π); e = √(λ1/λ0) elongation (≥1);
    None if the crop is empty or has ~zero mass."""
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
