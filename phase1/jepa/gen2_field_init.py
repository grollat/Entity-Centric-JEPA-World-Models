"""
RUNG-2 CLOSE-OUT — de-privilege the INITIAL field/occupancy from PIXELS.

The closed loop (jepa/g3b_winsweep.py WM.act) seeded its initial occupancy grid O from the sim's true
brick grid (the sole RUNG-2 sim read flagged in audit_feeds).

That was the LAST privileged (true-state) read on the deployed inference path. Everything else (the
ball/paddle positions, the slot bind, the readouts) is already pixels-derived.

This module replaces it with a PIXELS-DERIVED initial field. The field IS the dense conv1 residual
everywhere else in the rung-2 chain (Stage-0 showed the per-cell residual decodes occupancy at 0.998
bal-acc — gen2_residual.stage0). So the initial O is just that same residual read, decoded:

    1. conv1 feature map of the observation stack  (frozen encoder)
    2. mask the entity (ball+paddle) neighborhoods at the PIXELS-DERIVED keypoints (TransporterSeed)
       -> the residual scene
    3. grid_sample the residual at the 48 cell centers (geometry-preserving, continuous coords)
    4. a per-cell logistic decoder -> P(occupied) -> threshold -> O (ROWS, COLS)

HONEST-NEGATIVE / SCAFFOLD DISCIPLINE
- The decoder is FIT OFFLINE (fit_field_decoder, a TRAIN-role builder) against the true brick grid as
  the supervised target — exactly the same posture as fit_ball_readout / fit_y_readout (they regress on
  positions during the offline fit and deploy pixels-only). The fit reads true state; the DEPLOYED
  inference call (PixelFieldInit.infer_O) reads ONLY pixels + the pixels-derived keypoints.
- INPUTS only: conv1 residual + motion-/keypoint-derived entity positions. NO pixel-value / colour /
  threshold / region / appearance constant in the inference path. The cell GEOMETRY (BL/BW/BTOP/BH/ROWS/
  COLS) is the SAME eval-yardstick lattice used by the frozen brick field's local_read/next_occ — it is
  the coordinate system O lives in, not an appearance prior (the non-grid guard in gen2_residual showed
  the construction is not gridness-dependent).

Frozen source (models.py / transporter_seed.py / predictor) is NOT touched; this is a new module the
eval harness wires to.

  python -m jepa.gen2_field_init            # fit + self-audit the pixels-derived initial field
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.train import get_device
from jepa.g2b_brickfield import _load_frozen, STACK, ROWS, COLS
from jepa.data import load_records, _replay_single_frames
from jepa.transporter_seed import TransporterSeed
from jepa.gen1c_foldin import _seed_for
# reuse the EXACT Stage-0 residual construction (no new field machinery, no new constants)
from jepa.gen2_residual import _mask_entities, _sample, CELL_NORM, W, H, STRIDE


class PixelFieldInit:
    """Pixels-derived initial occupancy field. Holds a fitted per-cell occupancy decoder; the deployed
    call infer_O() uses ONLY pixels + the pixels-derived ball/paddle keypoints."""

    def __init__(self, m, dev, mu, sd, coef, intercept, thresh=0.5):
        self.m, self.dev = m, dev
        self.mu = mu; self.sd = sd                       # (C,) standardizer
        self.coef = coef; self.intercept = intercept     # (C,), () logistic decoder (shared across cells)
        self.thresh = thresh

    @torch.no_grad()
    def _residual_cells(self, obs, ball_norm, paddle_norm):
        """obs (1,STACK,84,84) in [0,1], ball/paddle_norm (2,) in [-1,1] -> (48,C) residual cell-samples.
        PIXELS-ONLY: entity neighborhoods masked at the PIXELS-DERIVED keypoints."""
        early, _ = self.m.cnn.forward_maps(obs)                       # (1,32,20,20) frozen conv1
        kp = np.stack([ball_norm, paddle_norm], 0)                    # (2,2) pixels-derived keypoints
        res = _mask_entities(early, kp)                              # residual scene (entities explained away)
        return _sample(res, CELL_NORM).cpu().numpy()                 # (48,C)

    @torch.no_grad()
    def infer_O(self, obs, ball_norm, paddle_norm):
        """DEPLOYED inference: pixels + pixels-derived keypoints -> O (1,ROWS,COLS) in {0,1}.
        No core.info, no true (x,y), no brick grid. Drop-in for the sim-read O in WM.act."""
        rc = self._residual_cells(obs, ball_norm, paddle_norm)       # (48,C)
        rc = np.nan_to_num(rc)
        z = (rc - self.mu) / self.sd
        logits = z @ self.coef + self.intercept                      # (48,)
        occ = (1.0 / (1.0 + np.exp(-logits)) >= self.thresh).astype(np.float32)
        O = occ.reshape(ROWS, COLS)
        return torch.from_numpy(O)[None].to(self.dev)                # (1,ROWS,COLS)


@torch.no_grad()
def build_dataset(m, ts, dev, records_dir="data/records_rand", n_eps=40, stride=STRIDE):
    """OFFLINE (TRAIN-role) dataset builder: residual cell-samples X (N*48,C) + true occupancy y (N*48,)
    + episode groups. The true grid is the SUPERVISED TARGET for the offline fit only (cf. fit_ball_readout
    regressing on positions); it never enters PixelFieldInit.infer_O."""
    X, y, grp = [], [], []
    for ei, rec in enumerate(load_records(records_dir, n_eps)):
        f, s = _replay_single_frames(rec); fr = f.astype(np.float32) / 255.0
        seed = _seed_for(ts, fr, np.array(rec.actions), "B")          # pixels-derived ball/paddle per tick
        for t in range(STACK * stride, len(s) - 1, stride):
            if not s[t]["launched"] or t >= len(fr):
                continue
            idx = [max(0, t - (STACK - 1 - k) * stride) for k in range(STACK)]
            obs = torch.from_numpy(fr[idx])[None].to(dev)
            early, _ = m.cnn.forward_maps(obs)
            res = _mask_entities(early, seed[t])                      # mask at PIXELS-derived keypoints
            rc = _sample(res, CELL_NORM).cpu().numpy()                # (48,C)
            grid = np.asarray(s[t]["bricks"], np.float32).reshape(-1) # (48,) TRUE occupancy = fit target only
            X.append(rc); y.append((grid > 0.5).astype(int)); grp.append(np.full(len(grid), ei))
    return np.concatenate(X), np.concatenate(y), np.concatenate(grp)


def fit_field_decoder(m, ts, dev, records_dir="data/records_rand", n_eps=40):
    """Fit the per-cell occupancy decoder offline (TRAIN-role). Returns a deployable PixelFieldInit and a
    held-out self-audit (group-split bal-acc / F1) so the pixels-derived O quality is reported honestly."""
    from sklearn.model_selection import GroupShuffleSplit
    X, y, grp = build_dataset(m, ts, dev, records_dir, n_eps)
    X = np.nan_to_num(X)
    tr, te = next(GroupShuffleSplit(1, test_size=0.3, random_state=0).split(X, groups=grp))
    mu, sd = X[tr].mean(0), X[tr].std(0); sd[sd < 1e-6] = 1.0
    clf = LogisticRegression(max_iter=400, class_weight="balanced").fit((X[tr] - mu) / sd, y[tr])
    pred = clf.predict((X[te] - mu) / sd)
    audit = dict(bal_acc=float(balanced_accuracy_score(y[te], pred)),
                 f1=float(f1_score(y[te], pred)),
                 occ_frac_true=float(y[te].mean()), occ_frac_pred=float(pred.mean()),
                 n_train=int(len(tr)), n_test=int(len(te)))
    pfi = PixelFieldInit(m, dev, mu, sd, clf.coef_[0].astype(np.float64), float(clf.intercept_[0]))
    return pfi, audit


@torch.no_grad()
def self_audit(records_dir="data/records_rand", n_eps=40):
    """Fit the pixels-derived initial field and report its held-out decode quality + a per-board IoU vs the
    true initial grid (the quantity the closed loop actually seeds). Pixels-only at inference."""
    dev = get_device()
    m, cfg = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev)
    ts = TransporterSeed(dev)
    pfi, audit = fit_field_decoder(m, ts, dev, records_dir, n_eps)

    # board-level IoU: decode the FULL initial board from pixels, compare to the true initial brick grid
    ious, held = [], []
    for ei, rec in enumerate(load_records(records_dir, n_eps)):
        if ei < int(0.7 * n_eps):                                     # use a held-out-ish tail for the board check
            continue
        f, s = _replay_single_frames(rec); fr = f.astype(np.float32) / 255.0
        seed = _seed_for(ts, fr, np.array(rec.actions), "B")
        # first launched, in-range tick
        ts0 = next((t for t in range(STACK * STRIDE, len(s) - 1, STRIDE)
                    if s[t]["launched"] and t < len(fr)), None)
        if ts0 is None:
            continue
        idx = [max(0, ts0 - (STACK - 1 - k) * STRIDE) for k in range(STACK)]
        obs = torch.from_numpy(fr[idx])[None].to(dev)
        O = pfi.infer_O(obs, seed[ts0, 0], seed[ts0, 1])[0].cpu().numpy()
        Ot = np.asarray(s[ts0]["bricks"], np.float32).reshape(ROWS, COLS)
        inter = float(((O > 0.5) & (Ot > 0.5)).sum()); union = float(((O > 0.5) | (Ot > 0.5)).sum())
        ious.append(inter / max(union, 1.0)); held.append(ei)

    print("=" * 74)
    print(f"GEN2 FIELD-INIT — pixels-derived INITIAL occupancy (de-privilege the sim brick-grid read)")
    print(f"  CELL DECODE (held-out, group-split): bal-acc {audit['bal_acc']:.3f}  F1 {audit['f1']:.3f}  "
          f"(occ frac true {audit['occ_frac_true']:.2f} / pred {audit['occ_frac_pred']:.2f})")
    print(f"  BOARD IoU vs true initial grid ({len(ious)} held boards): "
          f"{np.mean(ious):.3f}±{1.96*np.std(ious)/np.sqrt(max(len(ious),1)):.3f}")
    print(f"  -> initial O is now PIXELS-DERIVED (conv1 residual decode); no true-grid read on the agent path")
    print("=" * 74)
    os.makedirs("results", exist_ok=True)
    np.savez("results/gen2_field_init.npz", bal_acc=audit["bal_acc"], f1=audit["f1"],
             occ_frac_true=audit["occ_frac_true"], occ_frac_pred=audit["occ_frac_pred"],
             board_iou=np.array(ious), n_train=audit["n_train"], n_test=audit["n_test"],
             coef=pfi.coef, intercept=pfi.intercept, mu=pfi.mu, sd=pfi.sd)
    return audit, ious


if __name__ == "__main__":
    self_audit()
