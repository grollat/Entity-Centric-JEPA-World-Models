"""
Phase-3 probe — linear identifiability (spec §3.7, §1.3).

Freeze the model, extract the (online) slot set for many frames, and fit a
*linear* map from slots to the TRUE entity state (ball x,y,vx,vy; paddle x,vx),
compared against a nonlinear MLP probe. A small linear-vs-MLP gap with high
linear R^2 == the factors are linearly readable == linear identifiability.

Also reports per-slot R^2 so you can see which slot bound which entity
(the Phase-2 slot-binding signal) — never used in training, evaluation only.

  python -m jepa.probe --ckpt jepa/entity_jepa.pt --records data/records --limit 10
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")  # cosmetic sklearn convergence/overflow noise
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.models import EntityJEPA          # noqa: E402
from jepa.train import get_device           # noqa: E402


@torch.no_grad()
def extract(model, ds, device, max_samples=8000, batch=256):
    loader = DataLoader(ds, batch_size=batch, shuffle=True)
    S, B_, P = [], [], []
    n = 0
    for obs, action, nxt, ball, paddle in loader:
        slots = model.bind(obs.to(device)).cpu().numpy()   # (b,K,d)
        S.append(slots.reshape(slots.shape[0], -1))         # (b, K*d)
        B_.append(ball.numpy())
        P.append(paddle.numpy())
        n += slots.shape[0]
        if n >= max_samples:
            break
    X = np.concatenate(S).astype(np.float64)
    # Guard the linear algebra: kill any non-finite slot dims and clip outliers.
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    X = np.clip(X, -50.0, 50.0)
    return X, np.concatenate(B_), np.concatenate(P), X.shape


def _fit_report(X, Y, names, slots_per=None, d_slot=None):
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    from sklearn.metrics import r2_score
    from sklearn.model_selection import train_test_split

    Xtr, Xte, Ytr, Yte = train_test_split(X, Y, test_size=0.3, random_state=0)
    # standardize features; floor std at 1 for (near-)constant dims so we don't
    # divide by ~0 and blow up to inf (empty/inactive slots have dead dims).
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd < 1e-3] = 1.0
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd

    lin = Ridge(alpha=1.0).fit(Xtr, Ytr)
    mlp = MLPRegressor(hidden_layer_sizes=(128, 128), max_iter=300,
                       random_state=0).fit(Xtr, Ytr)
    lin_p, mlp_p = lin.predict(Xte), mlp.predict(Xte)
    print(f"\n{'target':10s} {'linear R2':>10s} {'mlp R2':>10s} {'gap':>8s}")
    for j, nm in enumerate(names):
        lr = r2_score(Yte[:, j], lin_p[:, j])
        mr = r2_score(Yte[:, j], mlp_p[:, j])
        print(f"{nm:10s} {lr:10.3f} {mr:10.3f} {mr-lr:8.3f}")
    return lin, mlp


def per_slot_binding(X, ball_xy, paddle_x, K, d):
    """Best single-slot linear R^2 for ball-x and paddle-x -> which slot binds what."""
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score
    from sklearn.model_selection import train_test_split
    print(f"\nper-slot linear R^2 (which slot binds which entity):")
    print(f"{'slot':>4s} {'ball_x':>8s} {'ball_y':>8s} {'paddle_x':>9s}")
    targets = np.column_stack([ball_xy[:, 0], ball_xy[:, 1], paddle_x])
    for k in range(K):
        Xk = X[:, k * d:(k + 1) * d]
        Xtr, Xte, Ytr, Yte = train_test_split(Xk, targets, test_size=0.3, random_state=0)
        r = Ridge(alpha=1.0).fit(Xtr, Ytr).predict(Xte)
        r2s = [r2_score(Yte[:, j], r[:, j]) for j in range(3)]
        print(f"{k:>4d} {r2s[0]:8.3f} {r2s[1]:8.3f} {r2s[2]:9.3f}")


def main(ckpt, records, limit, max_samples):
    dev = get_device()
    sd = torch.load(ckpt, map_location=dev)
    cfg = sd["config"]
    model = EntityJEPA(num_slots=cfg["num_slots"], d_slot=cfg["d_slot"],
                       pred_window=cfg.get("pred_window", 1)).to(dev)
    model.load_state_dict(sd["model"], strict=False)  # ignore training-only decoder
    model.eval()

    from jepa.data import make_dataset
    stride = cfg.get("stride", 1)
    ds = make_dataset(records, limit=limit, stride=stride)
    X, ball, paddle, _ = extract(model, ds, dev, max_samples=max_samples)
    print(f"probe on {X.shape[0]} samples, slot features dim {X.shape[1]} "
          f"(K={cfg['num_slots']} x d={cfg['d_slot']})")

    Y = np.column_stack([ball, paddle])   # ball x,y,vx,vy ; paddle x,vx
    names = ["ball_x", "ball_y", "ball_vx", "ball_vy", "paddle_x", "paddle_vx"]
    _fit_report(X, Y, names)
    per_slot_binding(X, ball, paddle[:, 0], cfg["num_slots"], cfg["d_slot"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="jepa/entity_jepa.pt")
    p.add_argument("--records", default="data/records")
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--max-samples", type=int, default=8000)
    args = p.parse_args()
    main(args.ckpt, args.records, args.limit, args.max_samples)
