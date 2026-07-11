"""Transporter keypoint primitives (differentiable), extracted from the Phase-1 transporter — the two functions
the proposer actually needs, with no legacy data/train dependencies.

  spatial_softmax : heatmaps -> sub-pixel keypoint coordinates (softmax-weighted mean).
  gaussian_maps   : keypoint coordinates -> soft Gaussian masks (for transport reconstruction).
"""
from __future__ import annotations
import torch
import torch.nn.functional as F


def spatial_softmax(maps):
    """(B,K,h,w) heatmaps -> (B,K,2) keypoints in [-1,1] (softmax-weighted mean over the grid)."""
    B, K, h, w = maps.shape
    p = F.softmax(maps.reshape(B, K, -1), dim=-1).reshape(B, K, h, w)
    xs = torch.linspace(-1, 1, w, device=maps.device)
    ys = torch.linspace(-1, 1, h, device=maps.device)
    ex = (p.sum(2) * xs).sum(-1)
    ey = (p.sum(3) * ys).sum(-1)
    return torch.stack([ex, ey], -1)


def gaussian_maps(kp, h, w, std=0.1):
    """(B,K,2) keypoints in [-1,1] -> (B,K,h,w) Gaussian masks of width `std`."""
    xs = torch.linspace(-1, 1, w, device=kp.device).view(1, 1, 1, w)
    ys = torch.linspace(-1, 1, h, device=kp.device).view(1, 1, h, 1)
    gx = torch.exp(-((xs - kp[..., 0:1].unsqueeze(-1)) ** 2) / (2 * std ** 2))
    gy = torch.exp(-((ys - kp[..., 1:2].unsqueeze(-1)) ** 2) / (2 * std ** 2))
    return gx * gy
