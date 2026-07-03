"""
GEN2 differential field channel — make erasure REPRESENTABLE, then (only if it is) measure writeability.

Erasure decoded at 0.647 from the static field (presence/level) vs occupancy 0.998 — the field carries
'is a brick here' but not 'did it just go'. Fix: add a TEMPORAL-DIFFERENCE channel to the field read,
computed the same appearance-free way the binder already does (motion_conv on the strided frame-diffs).

GATED + GUARDED, in order:
  STAGE 2  re-run the representability precheck on [presence ⊕ tempdiff]; PASS = bal-acc ≥ 0.75 -> proceed
  STAGE 3  no-regression: bounce ≥0.88, ghost ≤0.06, slot-reliance ≥ baseline (the temporal field is where
           entity MOTION lives — the real leak risk; check explicitly)
  STAGE 4  the built stride-3 depletion + bounce-consistency harness

This file runs STAGE 2 (the gate). Stages 3-4 run only if it passes.

  python -m jepa.gen2_differential_channel
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.train import get_device
from jepa.g2b_brickfield import _load_frozen, STACK, ROWS, COLS, BL, BW, BTOP, BH
from jepa.g2b_v21 import load_replays

STRIDE = 3
W, H = 200.0, 240.0
# 3×3 aperture cell offsets (continuous, normalized) — read the moved edge, not just the centre point
OFF3 = np.array([(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)], np.float32) * (2.0 / 20.0)
CELLS = np.array([[(BL + (c + 0.5) * BW) / W * 2 - 1, (BTOP + (r + 0.5) * BH) / H * 2 - 1]
                  for r in range(ROWS) for c in range(COLS)], np.float32)   # (48,2)


def _read3x3(fmap, centers):
    """fmap (1,C,20,20), centers (N,2) -> (N, 9*C): continuous 3×3 read at each cell."""
    grid = torch.from_numpy((centers[:, None, :] + OFF3[None]).astype(np.float32))[None].to(fmap.device)  # (1,N,9,2)
    out = F.grid_sample(fmap, grid, align_corners=False, padding_mode="zeros")[0]   # (C,N,9)
    C, N, P = out.shape
    return out.permute(1, 2, 0).reshape(N, P * C).cpu().numpy()


@torch.no_grad()
def precheck(n=40):
    dev = get_device(); m, cfg = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev)
    reps = load_replays("data/records_sparse", sparse=True, limit=260)[200:200 + n]
    Xp, Xa, y, grp = [], [], [], []
    for ei, (f, s, g) in enumerate(reps):
        g = g.reshape(g.shape[0], ROWS, COLS)
        for t in range(STACK * STRIDE, len(s) - STRIDE, STRIDE * 2):
            if not s[t]["launched"]:
                continue
            idx = [max(0, t - (STACK - 1 - k) * STRIDE) for k in range(STACK)]
            obs = torch.from_numpy(f[idx].astype(np.float32) / 255.0)[None].to(dev)
            presence, _ = m.cnn.forward_maps(obs)                                # conv1 (1,32,20,20) = LEVEL
            tempdiff = m.motion_conv(obs[:, 1:] - obs[:, :-1])                   # (1,16,20,20) = CHANGE (frame-diffs)
            occ = g[t].reshape(-1) > 0.5
            if occ.sum() == 0:
                continue
            nxt = g[min(t + STRIDE, len(g) - 1)].reshape(-1)
            cc = CELLS[occ]                                                       # CONTACT cells = occupied
            rp = _read3x3(presence, cc); ra = _read3x3(torch.cat([presence, tempdiff], 1), cc)
            for j, ci in enumerate(np.nonzero(occ)[0]):
                Xp.append(rp[j]); Xa.append(ra[j]); y.append(int(nxt[ci] < 0.5)); grp.append(ei)
    Xp = np.nan_to_num(np.array(Xp)); Xa = np.nan_to_num(np.array(Xa)); y = np.array(y); grp = np.array(grp)
    tr, te = next(GroupShuffleSplit(1, test_size=0.3, random_state=0).split(Xp, groups=grp))
    def bacc(X):
        mu, sd = X[tr].mean(0), X[tr].std(0); sd[sd < 1e-6] = 1
        clf = LogisticRegression(max_iter=500, class_weight="balanced").fit((X[tr] - mu) / sd, y[tr])
        return balanced_accuracy_score(y[te], clf.predict((X[te] - mu) / sd))
    ba_p, ba_a = bacc(Xp), bacc(Xa)
    print("=" * 76)
    print(f"GEN2 DIFFERENTIAL CHANNEL — representability precheck ({len(y)} occupied-cell samples, {int(y.sum())} flips)")
    print(f"  presence-only (conv1 3×3)        flip bal-acc {ba_p:.3f}   (reference: 0.647 single-point)")
    print(f"  presence ⊕ tempdiff (3×3)        flip bal-acc {ba_a:.3f}   (bar ≥ 0.75)")
    print(f"  -> {'PASS — erasure now representable; proceed to no-regression + rollout' if ba_a >= 0.75 else 'FAIL — tempdiff as built does not surface the change; localize (stride/compactness/aperture)'}")
    print("=" * 76)
    np.savez("results/gen2_write_decode_diff.npz", presence=ba_p, augmented=ba_a)
    return ba_a >= 0.75


if __name__ == "__main__":
    precheck()
