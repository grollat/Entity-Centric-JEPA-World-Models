"""
Scene-motion-rate front-ends (pixel-only, non-privileged).

The temporal regularizer (and the reconstruction's motion mask) consume an
ABSTRACT per-transition "scene-motion-rate" phi and a per-pixel motion mask.
The ESTIMATOR is swappable per domain — that's the design that generalizes:
  - BlobTrack: precise displacement of a small bright object on a static-ish
    background (THIS sim's ball). Correspondence-free (centroid tracking), so it
    doesn't care that the ball jumps further than its size — where dense optical
    flow fails (corr -0.02 vs true ball displacement).
  - FrameDiff: coarse |f1-f0| energy; robust fallback when no blob is found, and
    the source of the per-pixel reconstruction weight mask.
  - (optical flow / learned detectors are other front-ends for other domains.)

Pixels only. True state is used here ONLY as an eval oracle to validate phi.
"""
from __future__ import annotations

import numpy as np


class FrameDiff:
    """Coarse motion energy + per-pixel mask from |f1 - f0|."""
    def phi(self, f0: np.ndarray, f1: np.ndarray) -> float:
        d = np.abs(f1.astype(np.float32) - f0.astype(np.float32))
        return float(d.sum() / 255.0)

    def mask(self, frames: np.ndarray) -> np.ndarray:
        """frames: (C,H,W) stack in [0,1] -> (1,H,W) motion weight in [0,1]."""
        d = np.abs(frames[1:] - frames[:-1]).sum(0, keepdims=True)
        m = d / (d.max() + 1e-6)
        return m


class BlobTrack:
    """Precise displacement via bright-blob (ball) centroid tracking.

    The ball renders pure white (255); the paddle is gray (~200), so a high
    threshold isolates the ball. Centroid difference = displacement, in pixels.
    Returns None when the ball isn't visible (parked/lost) so the caller can
    fall back to FrameDiff.
    """
    def __init__(self, thresh: int = 230):
        self.thresh = thresh
        self._fallback = FrameDiff()

    def centroid(self, f: np.ndarray):
        m = f >= self.thresh
        if m.sum() == 0:
            return None
        ys, xs = np.nonzero(m)
        return np.array([xs.mean(), ys.mean()], dtype=np.float32)

    def phi(self, f0: np.ndarray, f1: np.ndarray) -> float:
        c0, c1 = self.centroid(f0), self.centroid(f1)
        if c0 is None or c1 is None:
            return self._fallback.phi(f0, f1)
        return float(np.hypot(*(c1 - c0)))

    def mask(self, frames: np.ndarray) -> np.ndarray:
        return self._fallback.mask(frames)   # per-pixel weight from frame-diff


def episode_phi(frames: np.ndarray, stride: int, estimator=None) -> np.ndarray:
    """phi for every step t -> t+stride over (T+1,H,W) uint8 frames."""
    est = estimator or BlobTrack()
    T = frames.shape[0]
    out = np.zeros(T, dtype=np.float32)
    for t in range(T - stride):
        out[t] = est.phi(frames[t], frames[t + stride])
    return out
