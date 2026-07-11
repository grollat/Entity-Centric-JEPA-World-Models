"""
Phase-B per-slot evaluation (gates measured PER-SLOT, never whole-latent).

  - per-slot within-slot std (health; every slot)
  - per-slot position probe: slot k -> ball xy & paddle x (specialization matrix)
  - ball-slot velocity from dynamics (re-establish the ceiling on a healthy rep)
  - ball-slot inv_pred vs inv_identity (the predictor finally beating copy, measured
    where it cannot hide behind the static slots)

  python -m jepa.phaseb_eval --ckpt jepa/entity_jepa_phaseB1.pt
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

import numpy as np
import torch
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.models import EntityJEPA          # noqa: E402
from jepa.train import get_device           # noqa: E402
from jepa.phaseb import PhaseBDataset, BALL_SLOT, PADDLE_SLOT  # noqa: E402
from jepa.data import load_records          # noqa: E402


def _r2(X, y):
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    from sklearn.metrics import r2_score
    from sklearn.model_selection import train_test_split
    X = np.clip(np.nan_to_num(X.astype(np.float64)), -50, 50)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd < 1e-4] = 1
    Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
    lin = Ridge(1.0).fit(Xtr, ytr).predict(Xte)
    mlp = MLPRegressor((128, 128), max_iter=300, random_state=0).fit(Xtr, ytr).predict(Xte)
    return r2_score(yte, lin), r2_score(yte, mlp)


@torch.no_grad()
def main(ckpt, records_dir, limit, max_samples):
    dev = get_device()
    sd = torch.load(ckpt, map_location=dev); cfg = sd["config"]
    m = EntityJEPA(num_slots=cfg["num_slots"], d_slot=cfg["d_slot"], use_decoder=True,
                   pred_window=cfg["pred_window"], conditional=True,
                   n_dynamic=cfg.get("n_dynamic", 2),
                   locality_tau=cfg.get("locality_tau", 0.15),
                   motion_content=cfg.get("motion_content", False)).to(dev)
    m.load_state_dict(sd["model"], strict=False); m.eval()
    stride = cfg["stride"]
    ds = PhaseBDataset(load_records(records_dir, limit), stride=stride, n_steps=cfg["n_steps"])
    loader = DataLoader(ds, batch_size=128, shuffle=True)
    K = cfg["num_slots"]

    Zc, Zn, BALL, PAD = [], [], [], []          # current slots, next slots (stride apart)
    invp = invi = 0.0; nb = 0
    for obs_seq, pos, actions, phi_b, phi_p, _bv, _bm, ball, paddle in loader:
        obs_seq, pos, actions = obs_seq.to(dev), pos.to(dev), actions.to(dev)
        z = [m.bind_cond(obs_seq[:, i], pos[:, i]) for i in range(cfg["pred_window"] + 1)]
        z_cur, z_next = z[cfg["pred_window"] - 1], z[cfg["pred_window"]]
        out = m.predictor(torch.stack(z[:cfg["pred_window"]], 1), actions[:, cfg["pred_window"] - 1],
                          effector_slot=PADDLE_SLOT)
        pred = z_cur + out                       # residual
        # ball-slot identity baseline
        invp += ((pred[:, BALL_SLOT] - z_next[:, BALL_SLOT]) ** 2).mean().item()
        invi += ((z_cur[:, BALL_SLOT] - z_next[:, BALL_SLOT]) ** 2).mean().item()
        Zc.append(z_cur.cpu().numpy()); Zn.append(z_next.cpu().numpy())
        BALL.append(ball.numpy()); PAD.append(paddle.numpy()); nb += 1
        if sum(x.shape[0] for x in BALL) >= max_samples:
            break
    Zc = np.concatenate(Zc); Zn = np.concatenate(Zn)
    BALL = np.concatenate(BALL); PAD = np.concatenate(PAD)

    print("=" * 60)
    print("per-slot within-slot std (health; want active slots ~[0.9,1.1]):")
    print("  " + "  ".join(f"s{k}:{Zc[:,k].std(0).mean():.3f}" for k in range(K)))
    print("=" * 60)
    print("per-slot POSITION probe — specialization (mlp R^2):")
    print(f"  {'slot':>4} {'ball_x':>7} {'ball_y':>7} {'paddle_x':>9}")
    M = {}
    for k in range(K):
        _, bx = _r2(Zc[:, k], BALL[:, 0]); _, by = _r2(Zc[:, k], BALL[:, 1])
        _, px = _r2(Zc[:, k], PAD[:, 0])
        M[k] = (bx, by, px)
        print(f"  {k:>4} {bx:7.3f} {by:7.3f} {px:9.3f}")
    # First-class specialization gate: diagonal high, OFF-DIAGONAL low.
    ball_on, ball_off = (M[BALL_SLOT][0] + M[BALL_SLOT][1]) / 2, M[BALL_SLOT][2]
    pad_on, pad_off = M[PADDLE_SLOT][2], (M[PADDLE_SLOT][0] + M[PADDLE_SLOT][1]) / 2
    diag = ball_on > 0.7 and pad_on > 0.7 and ball_off < 0.4 and pad_off < 0.4
    print(f"  GATE specialization: ball-slot ball={ball_on:.2f}/paddle={ball_off:.2f}, "
          f"paddle-slot paddle={pad_on:.2f}/ball={pad_off:.2f} -> "
          f"{'DIAGONAL ✓' if diag else 'SMEARED ✗ (off-diagonal too high)'}")
    print("=" * 60)
    print("ball-slot VELOCITY from dynamics (2-timestep), mlp R^2:")
    two = np.concatenate([Zc[:, BALL_SLOT], Zn[:, BALL_SLOT]], 1)
    _, vmag = _r2(two, BALL[:, 2:4])
    _, single = _r2(Zc[:, BALL_SLOT], BALL[:, 2:4])
    print(f"  single ball-slot: {single:.3f}    two-timestep ball-slot: {vmag:.3f}")
    print("=" * 60)
    print(f"ball-slot IDENTITY baseline (the key gate):")
    print(f"  inv_pred = {invp/nb:.5f}   inv_identity = {invi/nb:.5f}   "
          f"-> predictor {'BEATS' if invp < invi else 'does NOT beat'} copy")
    print("=" * 60)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="jepa/entity_jepa_phaseB1.pt")
    p.add_argument("--records", default="data/records,data/records_rand")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--max-samples", type=int, default=8000)
    args = p.parse_args()
    main(args.ckpt, args.records, args.limit, args.max_samples)
