"""Torch device selection — one place so every module loads to the same device."""
from __future__ import annotations
import torch


def get_device():
    """Best available torch device as a string: 'cuda' > 'mps' > 'cpu'. Pass straight to .to()/map_location."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def covariance_loss(z):
    """VICReg covariance term: penalize off-diagonal correlations between feature dims (decorrelation).
    z : (N, D) batch of flattened feature vectors (centered internally). Returns a scalar — sum of squared
    off-diagonal covariance entries / D — driving the encoder to spread info instead of collapsing."""
    n, d = z.shape
    z = z - z.mean(dim=0, keepdim=True)
    cov = (z.T @ z) / (n - 1)
    off = cov - torch.diag(torch.diag(cov))
    return (off ** 2).sum() / d
