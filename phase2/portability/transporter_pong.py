"""
Train the FROZEN Transporter (phase1/jepa/transporter.py — unsupervised keypoints, K=6) on PONG pixels.
The Transporter CLASS is reused unchanged; only the data feed is new (ledger #3 — data-loading, model
untouched). Saves phase2/portability/transporter_pong.pt and evals keypoint localization vs true state
(EVAL-ONLY) for all 3 entities.

    python -m portability.transporter_pong --train --steps 3500
    python -m portability.transporter_pong --eval
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from jepa.transporter import Transporter            # FROZEN class, reused
from jepa.train import get_device
from portability.pong_episodes import load_episodes, ENT_ORDER

CKPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "transporter_pong.pt")


def _frames(n_eps=40, base_seed=0):
    eps = load_episodes(n_eps, base_seed=base_seed, kind="mix")
    return [(f.astype(np.float32) / 255.0, e) for f, e, a in eps if len(f) > 25]


def train(steps=3500, bs=32, K=6, lr=1e-3, dmax=4):
    dev = get_device(); eps = _frames(40)
    print(f"transporter(pong) train: {len(eps)} eps, {sum(len(e[0]) for e in eps)} frames, K={K}")
    net = Transporter(K=K).to(dev); opt = torch.optim.Adam(net.parameters(), lr=lr)
    rng = np.random.default_rng(0); net.train(); t0 = time.time()
    for it in range(steps):
        xs, xt = [], []
        for _ in range(bs):
            f, _e = eps[rng.integers(len(eps))]
            t = rng.integers(0, len(f) - dmax - 1); d = rng.integers(1, dmax + 1)
            xs.append(f[t]); xt.append(f[t + d])
        xs = torch.from_numpy(np.stack(xs))[:, None].to(dev)
        xt = torch.from_numpy(np.stack(xt))[:, None].to(dev)
        recon, _ = net(xs, xt); loss = F.mse_loss(recon, xt)
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 250 == 0 or it == steps - 1:
            print(f"  step {it:>4}  recon-mse {loss.item():.5f}  ({time.time()-t0:.0f}s)")
    torch.save({"model": net.state_dict(), "K": K}, CKPT); print(f"saved {CKPT}")


def _fit(kx, true):
    A = np.vstack([kx, np.ones_like(kx)]).T
    c = np.linalg.lstsq(A, true, rcond=None)[0]
    return A @ c - true


@torch.no_grad()
def evaluate(n_eps=18, base_seed=500):
    """For each entity, find the best-matching keypoint and report calibrated localization error vs true
    (eval-only). W,H are Pong's playfield (200x240)."""
    dev = get_device(); sd = torch.load(CKPT, map_location=dev)
    net = Transporter(K=sd["K"]).to(dev); net.load_state_dict(sd["model"]); net.eval()
    W, H = 200.0, 240.0; eps = _frames(n_eps, base_seed=base_seed)
    KP, TRUE = [], []
    for f, e in eps:
        for t in range(len(f)):
            x = torch.from_numpy(f[t])[None, None].to(dev)
            KP.append(net.keypoints(x)[0].cpu().numpy()); TRUE.append(e[t])    # (K,2), (3,4)
    KP = np.array(KP); TRUE = np.array(TRUE); K = KP.shape[1]
    print("=" * 76); print(f"TRANSPORTER(pong) keypoints vs TRUE (eval-only), {len(KP)} frames, K={K}")
    used = set()
    for ei, name in enumerate(ENT_ORDER):
        tx, ty = TRUE[:, ei, 0], TRUE[:, ei, 1]
        best = (None, 1e9, 0, 0)
        for k in range(K):
            if k in used:
                continue
            err = np.median(np.hypot(_fit(KP[:, k, 0], tx), _fit(KP[:, k, 1], ty)))
            cx = abs(np.corrcoef(KP[:, k, 0], tx)[0, 1]); cy = abs(np.corrcoef(KP[:, k, 1], ty)[0, 1])
            if err < best[1]:
                best = (k, err, cx, cy)
        used.add(best[0])
        print(f"  {name:9s} kp#{best[0]}  err {best[1]:5.1f}px   corr_x {best[2]:.2f} corr_y {best[3]:.2f}")
    print("=" * 76)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--train", action="store_true"); p.add_argument("--eval", action="store_true")
    p.add_argument("--steps", type=int, default=3500); p.add_argument("--K", type=int, default=6)
    a = p.parse_args()
    if a.train:
        train(steps=a.steps, K=a.K)
    if a.eval:
        evaluate()
