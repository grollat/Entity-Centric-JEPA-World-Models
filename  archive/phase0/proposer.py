"""
Stage-A structured proposer (learned, sub-pixel, variable-count). Transporter-style dense keypoint detector
(reuses `phase1/jepa/transporter.spatial_softmax` / `gaussian_maps` / transport-recon), extended for Phase 0:
  • M1 multi-channel input {L, RG, BY, motion=|ΔL|} (magno motion + parvo chroma) — not grayscale.
  • PRESENCE π per slot = peak sharpness of its keypoint heatmap → an objectness logit (variable count by
    thresholding; an unused channel stays flat → low π).  R6 structured field.
  • appearance embedding `e` = feature descriptor sampled at the keypoint (the re-id signal for Stage-B).  R2/R3.
  • position p = local spatial-softmax → sub-pixel.  (orientation o read separately on a foveal crop — M2.)
Self-supervised: transport reconstruction of luminance (R1 local read preserved — no slot-attention competition).
"""
from __future__ import annotations
import os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase1")
sys.path.insert(0, _PHASE1)
from jepa.transporter import spatial_softmax, gaussian_maps


def local_spatial_softmax(maps, win=2, temp=0.5):
    """R2 sub-pixel: argmax peak per map, then spatial-softmax in a ±win WINDOW around it (a GLOBAL softmax
    averages multiple lobes → coarse ~4-6px; local window → sub-pixel). maps (B,K,h,w) → (B,K,2) in [-1,1]."""
    B, K, h, w = maps.shape
    flat = maps.reshape(B, K, -1); idx = flat.argmax(-1)
    py = (idx // w).float(); px = (idx % w).float()
    ys = torch.arange(h, device=maps.device).view(1, 1, h, 1)
    xs = torch.arange(w, device=maps.device).view(1, 1, 1, w)
    mask = ((ys - py.view(B, K, 1, 1)).abs() <= win) & ((xs - px.view(B, K, 1, 1)).abs() <= win)
    mm = torch.where(mask, maps / temp, torch.full_like(maps, -1e9))
    p = F.softmax(mm.reshape(B, K, -1), -1).reshape(B, K, h, w)
    gx = torch.linspace(-1, 1, w, device=maps.device); gy = torch.linspace(-1, 1, h, device=maps.device)
    ex = (p.sum(2) * gx).sum(-1); ey = (p.sum(3) * gy).sum(-1)
    return torch.stack([ex, ey], -1)


def _trunk(in_ch, out):
    return nn.Sequential(
        nn.Conv2d(in_ch, 32, 7, 1, 3), nn.BatchNorm2d(32), nn.ReLU(),
        nn.Conv2d(32, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(),
        nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),       # 84 -> 42
        nn.Conv2d(64, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(),
        nn.Conv2d(64, out, 3, 2, 1), nn.BatchNorm2d(out), nn.ReLU(),     # 42 -> 21
    )


class Proposer(nn.Module):
    def __init__(self, K=8, C=128, in_ch=4, e_dim=16):
        super().__init__()
        self.K = K
        self.feat = _trunk(in_ch, C)
        self.kpt_trunk = _trunk(in_ch, C)
        self.kpt_head = nn.Conv2d(C, K, 1)
        self.e_head = nn.Conv2d(C, e_dim, 1)                              # appearance descriptor map
        self.refine = nn.Sequential(
            nn.Conv2d(C, C, 3, 1, 1), nn.BatchNorm2d(C), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(C, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 1, 1),                                          # reconstruct luminance
        )

    def detect(self, x):
        """x (B,in_ch,84,84) → kp (B,K,2)[-1,1], presence (B,K), e (B,K,e_dim)."""
        m = self.kpt_head(self.kpt_trunk(x))                             # (B,K,h,w)
        kp = local_spatial_softmax(m)
        B, K, h, w = m.shape
        flat = m.reshape(B, K, -1)
        # presence = peak sharpness: how concentrated the softmax is (max prob) × peak magnitude, squashed.
        peak = flat.max(-1).values                                       # (B,K) pre-softmax peak
        conc = F.softmax(flat, -1).max(-1).values                        # (B,K) concentration (sharp ⇒ object)
        presence = torch.sigmoid(4.0 * (conc * h * w / 8.0 - 1.0))       # ~1 sharp peak, ~0 flat map
        emap = self.e_head(self.feat(x))                                 # (B,e_dim,h,w)
        e = F.grid_sample(emap, kp[:, :, None, :], mode="bilinear", align_corners=True).squeeze(-1).permute(0, 2, 1)
        return kp, presence, e, peak

    def forward(self, xs, xt):
        # TRAINING uses GLOBAL spatial-softmax (differentiable migration — keypoints can move across the map to
        # objects); detect() uses the LOCAL window softmax for sub-pixel precision at inference. (argmax-window
        # is non-differentiable for migration, so local is inference-only.)
        fs, ft = self.feat(xs), self.feat(xt)
        ks = spatial_softmax(self.kpt_head(self.kpt_trunk(xs)))
        kt = spatial_softmax(self.kpt_head(self.kpt_trunk(xt)))
        h, w = fs.shape[-2:]
        hs = gaussian_maps(ks, h, w).sum(1, keepdim=True).clamp(0, 1)
        ht = gaussian_maps(kt, h, w).sum(1, keepdim=True).clamp(0, 1)
        transported = fs * (1 - hs) * (1 - ht) + ft * ht
        return self.refine(transported), kt
