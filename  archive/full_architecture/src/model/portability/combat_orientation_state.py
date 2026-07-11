"""
Minimal device + VICReg-covariance utilities used across the architecture.

Historically these two functions lived deep in the phase-2 `portability` package (get_device came from
`jepa.train`, covariance_loss from `jepa.models`); the full architecture only ever imported these two symbols
from it, so `src/` vendors just them here. The module keeps its historical import name
(`portability.combat_orientation_state as cos`) so no call site had to change.
"""
import torch


def get_device():
    """Return the best available torch device string.

    Preference order: CUDA (NVIDIA) → MPS (Apple Silicon) → CPU. Returned as a plain string so it can be passed
    straight to `.to(device)` / `torch.load(map_location=...)`. Takes no arguments.
    """
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def covariance_loss(z):
    """VICReg covariance term: penalize off-diagonal correlations between feature dimensions (decorrelation).

    Parameters
    ----------
    z : torch.Tensor, shape (N, D)
        A batch of N flattened feature vectors of dimension D (e.g. pooled slot latents). Centered internally.

    Returns
    -------
    torch.Tensor (scalar)
        Sum of squared off-diagonal entries of the D×D empirical covariance, divided by D. Drives the encoder to
        spread information across dimensions instead of collapsing onto a few correlated axes.
    """
    n, d = z.shape
    z = z - z.mean(dim=0, keepdim=True)
    cov = (z.T @ z) / (n - 1)
    off = cov - torch.diag(torch.diag(cov))
    return (off ** 2).sum() / d
