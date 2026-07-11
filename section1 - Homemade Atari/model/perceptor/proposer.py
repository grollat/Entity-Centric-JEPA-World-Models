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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.transporter import spatial_softmax, gaussian_maps


def local_spatial_softmax(maps, win=2, temp=0.5):
    """R2 sub-pixel: argmax peak per map, then spatial-softmax in a ±win WINDOW around it (a GLOBAL softmax
    averages multiple lobes → coarse ~4-6px; local window → sub-pixel). maps (B,K,h,w) → (B,K,2) in [-1,1].
    maps : tensor (B,K,h,w) — K per-keypoint heatmaps (pre-softmax logits) for a batch of B.
    win : int — half-side of the square window (px, in heatmap grid units) kept around each map's argmax peak.
    temp : float — softmax temperature applied to the windowed logits (lower ⇒ sharper, tighter to the peak).
    returns : tensor (B,K,2) — sub-pixel keypoint coords [ex,ey] in [-1,1] (softmax-weighted mean over the window)."""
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
    """conv backbone: (in_ch,84,84) → (out,21,21) via two stride-2 downsamples (84→42→21), BN+ReLU throughout.
    in_ch : int — number of input channels (4 for the M1 [L,RG,BY,motion] stack).
    out : int — number of output feature channels of the final conv (C for feat/kpt trunks).
    returns : nn.Sequential — the stacked conv/BN/ReLU trunk module."""
    return nn.Sequential(
        nn.Conv2d(in_ch, 32, 7, 1, 3), nn.BatchNorm2d(32), nn.ReLU(),
        nn.Conv2d(32, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(),
        nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),       # 84 -> 42
        nn.Conv2d(64, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(),
        nn.Conv2d(64, out, 3, 2, 1), nn.BatchNorm2d(out), nn.ReLU(),     # 42 -> 21
    )


class Proposer(nn.Module):
    def __init__(self, K=8, C=128, in_ch=4, e_dim=16):
        """build the proposer heads: a feature trunk (feat), a keypoint trunk+head (K maps), an appearance head
        (e_dim map) and a transport-recon refine/upsample tower.
        K : int — number of unordered keypoint slots / heatmap channels emitted.
        C : int — trunk feature width (channels out of feat/kpt_trunk).
        in_ch : int — input channels (4 = M1 [L,RG,BY,motion]).
        e_dim : int — dimensionality of the per-keypoint appearance descriptor `e`."""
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

    def _presence(self, m):
        """objectness per keypoint from heatmap SHARPNESS (concentration). Shared by detect() and forward() so the
        transport is gated by the SAME presence the perceived seed reads. m : (B,K,h,w) raw kpt heatmap → (B,K) in
        [0,1] (~1 for a sharp/concentrated peak = a real object, ~0 for a flat map = nothing there)."""
        B, K, h, w = m.shape
        conc = F.softmax(m.reshape(B, K, -1), -1).max(-1).values         # (B,K) concentration (sharp ⇒ object)
        return torch.sigmoid(4.0 * (conc * h * w / 8.0 - 1.0))

    def detect(self, x):
        """x (B,in_ch,84,84) → kp (B,K,2)[-1,1], presence (B,K), e (B,K,e_dim).
        x : tensor (B,in_ch,84,84) — batch of M1 4-channel frames.
        returns : (kp, presence, e, peak) — kp (B,K,2) sub-pixel keypoints in [-1,1];
                  presence (B,K) objectness in [0,1] (sigmoid of peak-sharpness/concentration);
                  e (B,K,e_dim) appearance descriptor grid-sampled at each keypoint;
                  peak (B,K) pre-softmax heatmap peak magnitude."""
        m = self.kpt_head(self.kpt_trunk(x))                             # (B,K,h,w)
        kp = local_spatial_softmax(m)
        peak = m.reshape(m.shape[0], m.shape[1], -1).max(-1).values      # (B,K) pre-softmax peak
        presence = self._presence(m)                                     # (B,K) objectness (heatmap sharpness)
        emap = self.e_head(self.feat(x))                                 # (B,e_dim,h,w)
        e = F.grid_sample(emap, kp[:, :, None, :], mode="bilinear", align_corners=True).squeeze(-1).permute(0, 2, 1)
        return kp, presence, e, peak

    def forward(self, xs, xt):
        """training pass: transport source features into the target's keypoint regions, then reconstruct luminance.
        xs : tensor (B,in_ch,84,84) — SOURCE frame (its features are transported outside both keypoint masks).
        xt : tensor (B,in_ch,84,84) — TARGET frame (GAP steps later; supplies the features inside its keypoints).
        returns : (recon, kt) — recon (B,1,84,84) reconstructed target luminance; kt (B,K,2) target keypoints in [-1,1]."""
        # TRAINING uses GLOBAL spatial-softmax (differentiable migration — keypoints can move across the map to
        # objects); detect() uses the LOCAL window softmax for sub-pixel precision at inference. (argmax-window
        # is non-differentiable for migration, so local is inference-only.)
        fs, ft = self.feat(xs), self.feat(xt)
        ms = self.kpt_head(self.kpt_trunk(xs)); mt = self.kpt_head(self.kpt_trunk(xt))
        ks = spatial_softmax(ms); kt = spatial_softmax(mt)
        h, w = fs.shape[-2:]
        # PLAIN transport (pre-dedupe): union of all keypoint Gaussians, ungated. The presence-gated variant (each
        # Gaussian weighted by its objectness) was the lever the sparsity/redundancy dedup used to prune duplicates —
        # removed with the dedup (grollat 2026-07-09: dedup is unproven + destabilized training / killed ghost heads;
        # duplicate slots are accepted, the world model can down-weight them).
        hs = gaussian_maps(ks, h, w).sum(1, keepdim=True).clamp(0, 1)
        ht = gaussian_maps(kt, h, w).sum(1, keepdim=True).clamp(0, 1)
        transported = fs * (1 - hs) * (1 - ht) + ft * ht
        return self.refine(transported), kt
