"""
Offline dense optical flow (Farneback, OpenCV) — model-independent, precomputed.

Used by the Phase-A temporal regularizer (spec A.2): per transition we summarize
scene motion as phi = 95th-percentile flow magnitude (robust to the tiny ball
being a small fraction of pixels — the plain mean dilutes it). Flow is computed
between the most-recent frame of the stack at step t and at step t+stride (the
two frames whose scene change the latent step must explain).

True state is NOT used here for the model; the sim's true ball displacement is
used ONLY as an eval oracle to validate flow quality (A.2).
"""
from __future__ import annotations

import numpy as np

try:
    import cv2
    _HAS_CV2 = True
except Exception:  # pragma: no cover
    _HAS_CV2 = False


def farneback_flow(f0: np.ndarray, f1: np.ndarray) -> np.ndarray:
    """Dense flow (H,W,2) between two uint8 grayscale frames."""
    assert _HAS_CV2, "opencv not installed"
    return cv2.calcOpticalFlowFarneback(
        f0, f1, None, pyr_scale=0.5, levels=3, winsize=11,
        iterations=3, poly_n=5, poly_sigma=1.1, flags=0)


def flow_phi(f0: np.ndarray, f1: np.ndarray, pct: float = 95.0) -> float:
    """Robust scalar motion summary: pct-th percentile of flow magnitude."""
    fl = farneback_flow(f0, f1)
    mag = np.sqrt((fl ** 2).sum(-1))
    return float(np.percentile(mag, pct))


def episode_phi(frames: np.ndarray, stride: int, pct: float = 95.0) -> np.ndarray:
    """phi for every step t -> t+stride over a (T+1,H,W) uint8 frame sequence."""
    T = frames.shape[0]
    out = np.zeros(T, dtype=np.float32)
    for t in range(T - stride):
        out[t] = flow_phi(frames[t], frames[t + stride], pct)
    return out
