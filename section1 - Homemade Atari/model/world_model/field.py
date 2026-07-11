"""
STAGE 1 — ResidualField + ResidualCoupling (pixels-only, NO grid, NO region mask, NO slot naming).

field = the dense conv1 residual after the entity neighborhoods are masked (Stage-0 substrate). The
coupling is the small NEW trained part (Stage 2): each slot reads the residual at ITS OWN continuous
position (grid_sample, not row/col) and a shared zero-init MLP injects into that slot's predictor
input — applied to EVERY slot (learned routing; which slot the coupling lands on is read off by argmax,
never assumed). A small break head gives the entity→environment update (mutable). Predictor FROZEN.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

PADDLE_SLOT = 1                            # (BALL_SLOT, PADDLE_SLOT) = (0, 1); the predictor's action-routing slot

CRES = 32                                  # conv1 channels = residual channels
# fixed reading positions for the 3 static slots — placed in the LOWER play area (NOT the brick band),
# so they don't trivially read bricks and confound routing; distractors the loss should null.
STATIC_POS = torch.tensor([[-0.6, 0.5], [0.0, 0.5], [0.6, 0.5]], dtype=torch.float32)


def mask_residual(early, ent_norm, rad=1):
    """early (B,32,20,20) conv1; ent_norm (B,E,2) entity positions in [-1,1] -> zero their neighborhoods."""
    res = early.clone(); _, _, h, w = early.shape
    gx = ((ent_norm[..., 0] + 1) / 2 * (w - 1)).round().long().clamp(0, w - 1)
    gy = ((ent_norm[..., 1] + 1) / 2 * (h - 1)).round().long().clamp(0, h - 1)
    for b in range(res.shape[0]):
        for e in range(ent_norm.shape[1]):
            res[b, :, max(0, gy[b, e] - rad):gy[b, e] + rad + 1, max(0, gx[b, e] - rad):gx[b, e] + rad + 1] = 0.0
    return res


class ResidualCoupling(nn.Module):
    def __init__(self, d, cres=CRES):
        super().__init__()
        self.inj = nn.Sequential(nn.Linear(cres, 64), nn.ReLU(), nn.Linear(64, d))
        nn.init.zeros_(self.inj[-1].weight); nn.init.zeros_(self.inj[-1].bias)   # start at frozen-core no-op
        self.brk = nn.Sequential(nn.Linear(cres, 32), nn.ReLU(), nn.Linear(32, 2))  # entity->env: break location

    def read(self, res, pos_norm):
        """res (B,32,20,20), pos_norm (B,K,2) -> (B,K,32) local residual read at each slot's position."""
        g = pos_norm[:, :, None, :]
        return F.grid_sample(res, g, align_corners=False, padding_mode="zeros")[..., 0].permute(0, 2, 1)

    def couple(self, z1, res, slot_pos):
        """inject the residual read into EVERY slot (no mask, no naming). returns (z1m, inj)."""
        inj = self.inj(self.read(res, slot_pos))      # (B,K,d), zero-init
        return z1 + inj, inj

    def pred_full(self, m, z0, z1, res, slot_pos, act):
        z1m, inj = self.couple(z1, res, slot_pos)
        return z1 + m.predictor(torch.stack([z0, z1m], 1), act, effector_slot=PADDLE_SLOT), inj

    def break_loc(self, res, ball_pos):
        """entity->environment: predict the break location from the residual read at the ball's position."""
        r = self.read(res, ball_pos[:, None, :])[:, 0]   # (B,32)
        return self.brk(r)                               # (B,2) predicted break (x,y) sim


def slot_positions(ball_norm, paddle_norm, B, dev):
    """(B,5,2): ball, paddle, 3 static (fixed upper-field readers). No row/col, no region constants."""
    sp = STATIC_POS.to(dev)[None].expand(B, -1, -1)
    return torch.cat([ball_norm[:, None, :], paddle_norm[:, None, :], sp], 1)
