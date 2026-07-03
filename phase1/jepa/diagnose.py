"""
Two cheap disambiguating diagnostics before committing to a Phase-2/3 fix.

(1) IDENTITY BASELINE — is the predictor doing anything beyond identity?
    Compare, on the SAME batches:
      inv_pred     = MSE(predictor(z_t, a), sg z_{t+1})   (the trained loss)
      inv_identity = MSE(z_t,               z_{t+1})       (no predictor at all)
      target_var   = MSE(z_{t+1}, batch-mean)             (signal to explain)
    If inv_identity ~ inv_pred -> predictor ~= identity, embedding is temporally
    lazy (shortcut). If inv_identity >> inv_pred -> predictor genuinely models
    change, so the velocity gap lives in the *encoding*, not the dynamics.

(2) WHERE IS VELOCITY — did the encoder ever extract motion from the 4-stack?
    Probe ball velocity R^2 from:
      - slots (true 4-frame stack)
      - CNN features (true 4-frame stack)   -> is motion in the conv, lost by binder?
      - slots (single frame repeated 4x)    -> floor: one frame has no motion
    If true-stack ~ single-frame floor, the encoder isn't using the stack.

  python -m jepa.diagnose --ckpt jepa/entity_jepa_combined.pt \
      --records "data/records,data/records_rand" --limit 20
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
from jepa.data import SequenceDataset        # noqa: E402


@torch.no_grad()
def identity_baseline(model, records, dev, stride, batches=40, batch=128):
    """Step over the TRAINING stride (not 1 tick) so inv_identity is meaningful:
    with strided stacks, consecutive 1-tick stacks overlap 3/4 and look identical
    regardless of laziness. Uses the windowed predictor when present."""
    from torch.utils.data import DataLoader
    win = getattr(model, "pred_window", 1)
    ds = SequenceDataset(records, horizon=win, stride=stride)   # frames 0..win (win steps)
    loader = DataLoader(ds, batch_size=batch, shuffle=True)
    inv_pred = inv_id = 0.0
    n = 0
    targets = []
    for i, (obs_seq, acts, ball, paddle) in enumerate(loader):
        if i >= batches:
            break
        obs_seq, acts = obs_seq.to(dev), acts.to(dev)
        zs = [model.bind(obs_seq[:, j]) for j in range(win + 1)]
        z_cur, z_next = zs[win - 1], zs[win]                 # one strided step
        if win > 1:
            out = model.predictor(torch.stack(zs[:win], 1), acts[:, win - 1])
        else:
            out = model.predictor(z_cur, acts[:, 0])
        pred = (z_cur + out) if getattr(model, "pred_residual", False) else out
        inv_pred += torch.mean((pred - z_next) ** 2).item()
        inv_id += torch.mean((z_cur - z_next) ** 2).item()
        targets.append(z_next.reshape(-1, z_next.shape[-1]).cpu())
        n += 1
    T = torch.cat(targets)
    tvar = torch.mean((T - T.mean(0, keepdim=True)) ** 2).item()
    return inv_pred / n, inv_id / n, tvar


@torch.no_grad()
def _features(model, ds, dev, max_samples=8000, batch=256):
    """Collect (slots_stack, slots_singleframe, cnn_feats, ball, paddle)."""
    loader = DataLoader(ds, batch_size=batch, shuffle=True)
    Ss, Ssf, Sc, Bl, Pl = [], [], [], [], []
    n = 0
    for obs, action, nxt, ball, paddle in loader:
        obs = obs.to(dev)
        slots = model.bind(obs)                                  # (b,K,d)
        single = obs[:, -1:].repeat(1, obs.shape[1], 1, 1)       # kill motion
        slots_sf = model.bind(single)
        cnn = model.cnn(obs)                                     # (b,49,64)
        Ss.append(slots.reshape(slots.shape[0], -1).cpu().numpy())
        Ssf.append(slots_sf.reshape(slots_sf.shape[0], -1).cpu().numpy())
        Sc.append(cnn.reshape(cnn.shape[0], -1).cpu().numpy())
        Bl.append(ball.numpy()); Pl.append(paddle.numpy())
        n += obs.shape[0]
        if n >= max_samples:
            break
    san = lambda A: np.clip(np.nan_to_num(np.concatenate(A).astype(np.float64)), -50, 50)
    return san(Ss), san(Ssf), san(Sc), np.concatenate(Bl), np.concatenate(Pl)


def _r2(X, y):
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    from sklearn.metrics import r2_score
    from sklearn.model_selection import train_test_split
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd < 1e-3] = 1.0
    Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
    lin = Ridge(alpha=1.0).fit(Xtr, ytr).predict(Xte)
    mlp = MLPRegressor((128, 128), max_iter=300, random_state=0).fit(Xtr, ytr).predict(Xte)
    return r2_score(yte, lin), r2_score(yte, mlp)


def main(ckpt, records, limit, max_samples):
    dev = get_device()
    sd = torch.load(ckpt, map_location=dev)
    cfg = sd["config"]
    model = EntityJEPA(num_slots=cfg["num_slots"], d_slot=cfg["d_slot"],
                       pred_window=cfg.get("pred_window", 1)).to(dev)
    model.load_state_dict(sd["model"], strict=False)  # ignore training-only decoder
    model.pred_residual = cfg.get("residual", False)
    model.eval()
    from jepa.data import make_dataset
    stride = cfg.get("stride", 1)
    print(f"(using stride={stride} stacks to match the checkpoint)")
    ds = make_dataset(records, limit=limit, stride=stride)

    from jepa.data import load_records
    rec_list = load_records(records, limit=limit)
    print("=" * 64)
    print("(1) IDENTITY BASELINE — is the predictor more than identity? (stepped by stride)")
    inv_pred, inv_id, tvar = identity_baseline(model, rec_list, dev, stride)
    print(f"    inv_pred     (predictor MSE)              = {inv_pred:.5f}")
    print(f"    inv_identity (z_t vs z_t+stride, no pred) = {inv_id:.5f}")
    print(f"    target_var   (predict-the-mean MSE) = {tvar:.5f}")
    ratio = inv_id / max(inv_pred, 1e-9)
    print(f"    -> identity/pred ratio = {ratio:.2f}; "
          f"predictor explains {100*(1-inv_pred/max(inv_id,1e-9)):.1f}% of frame-to-frame change")
    if ratio < 1.5:
        print("    VERDICT: predictor ~= identity -> embedding is TEMPORALLY LAZY (shortcut).")
    else:
        print("    VERDICT: predictor genuinely models change -> velocity gap is an ENCODING issue.")

    print("=" * 64)
    print("(2) WHERE IS VELOCITY — did the encoder use the 4-frame stack?")
    Ss, Ssf, Sc, ball, paddle = _features(model, ds, dev, max_samples)
    vel = ball[:, 2:4]            # ball vx, vy
    pos = ball[:, 0:2]            # ball x, y (sanity: recoverable from 1 frame)
    print(f"    {'features':22s} {'pos linR2':>10s} {'vel linR2':>10s} {'vel mlpR2':>10s}")
    for name, X in [("slots (4-stack)", Ss), ("CNN feats (4-stack)", Sc),
                    ("slots (single frame)", Ssf)]:
        pl, _ = _r2(X, pos)
        vl, vm = _r2(X, vel)
        print(f"    {name:22s} {pl:10.3f} {vl:10.3f} {vm:10.3f}")
    print("    (if 4-stack vel ~ single-frame vel, motion was never extracted)")
    print("=" * 64)

    print("(3) VELOCITY FROM SLOT DYNAMICS — velocity is a temporal quantity.")
    print("    A single static slot encodes position; velocity lives in the slot's")
    print("    CHANGE over time (how the predictor actually consumes it).")
    velocity_from_dynamics(model, records, limit, dev, cfg)
    print("=" * 64)


@torch.no_grad()
def _slot_pairs(model, records, limit, dev, stride, max_samples=8000):
    from jepa.data import make_seq_dataset
    ds = make_seq_dataset(records, limit=limit, horizon=1, stride=stride)
    loader = DataLoader(ds, batch_size=256, shuffle=True)
    S0, S1, VEL = [], [], []
    n = 0
    for obs_seq, acts, ball, paddle in loader:
        z0 = model.bind(obs_seq[:, 0].to(dev)).reshape(obs_seq.shape[0], -1).cpu().numpy()
        z1 = model.bind(obs_seq[:, 1].to(dev)).reshape(obs_seq.shape[0], -1).cpu().numpy()
        S0.append(z0); S1.append(z1); VEL.append(ball[:, 2:4].numpy())
        n += z0.shape[0]
        if n >= max_samples:
            break
    san = lambda A: np.clip(np.nan_to_num(np.concatenate(A).astype(np.float64)), -50, 50)
    return san(S0), san(S1), np.concatenate(VEL)


def velocity_from_dynamics(model, records, limit, dev, cfg):
    stride = cfg.get("stride", 1)
    S0, S1, VEL = _slot_pairs(model, records, limit, dev, stride)
    print(f"    {'velocity source':24s} {'linR2':>8s} {'mlpR2':>8s}")
    for name, X in [("single slot z(t)", S0),
                    ("slot difference z1-z0", S1 - S0),
                    ("two timesteps [z0,z1]", np.concatenate([S0, S1], 1))]:
        l, m = _r2(X, VEL)
        print(f"    {name:24s} {l:8.3f} {m:8.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="jepa/entity_jepa_combined.pt")
    p.add_argument("--records", default="data/records,data/records_rand")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--max-samples", type=int, default=8000)
    args = p.parse_args()
    main(args.ckpt, args.records, args.limit, args.max_samples)
