"""
Train the FROZEN Transporter (phase1/jepa/transporter.py) on COMBAT pixels (K=8 — more entities + maze
clutter than Pong). The class is reused unchanged; only the data feed is new. Saves transporter_combat.pt
and evals keypoint localization vs the true TANK positions (EVAL-ONLY). De-risk: do keypoints land on the
moving tanks (and not the static maze walls)? The transport objective reconstructs MOVED features, so static
walls should be ignored.

    python -m portability.transporter_combat --train --steps 4000
    python -m portability.transporter_combat --eval
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from jepa.transporter import Transporter
from jepa.train import get_device
from portability.combat_episodes import load_episodes, TANKS

CKPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "transporter_combat.pt")
ENGAGED_CKPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "transporter_combat_engaged.pt")
W, H = 200.0, 240.0


def _frames(n_eps=60, base=0, engaged_frac=0.0):
    """roam episodes + (engaged_frac) aimed-duel episodes — so the detector handles BOTH regimes and learns to
    place keypoints amid dense shells (the engaged regime that broke the roam-only detector)."""
    n_eng = int(round(n_eps * engaged_frac)); n_roam = n_eps - n_eng
    out = [(f.astype(np.float32) / 255.0, tanks) for f, tanks, _h, _a, _s in load_episodes(n_roam, base) if len(f) > 25]
    if n_eng:
        out += [(f.astype(np.float32) / 255.0, tanks) for f, tanks, _h, _a, _s
                in load_episodes(n_eng, base + n_roam, policy="aim") if len(f) > 25]
    return out


def train(steps=4000, bs=32, K=8, lr=1e-3, dmax=4, engaged_frac=0.0, ckpt=CKPT):
    dev = get_device(); eps = _frames(60, engaged_frac=engaged_frac)
    print(f"transporter(combat) train: {len(eps)} eps, {sum(len(e[0]) for e in eps)} frames, K={K}")
    net = Transporter(K=K).to(dev); opt = torch.optim.Adam(net.parameters(), lr=lr)
    rng = np.random.default_rng(0); net.train(); t0 = time.time()
    for it in range(steps):
        xs, xt = [], []
        for _ in range(bs):
            f, _t = eps[rng.integers(len(eps))]
            t = rng.integers(0, len(f) - dmax - 1); d = rng.integers(1, dmax + 1)
            xs.append(f[t]); xt.append(f[t + d])
        xs = torch.from_numpy(np.stack(xs))[:, None].to(dev); xt = torch.from_numpy(np.stack(xt))[:, None].to(dev)
        recon, _ = net(xs, xt); loss = F.mse_loss(recon, xt)
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 250 == 0 or it == steps - 1:
            print(f"  step {it:>4}  recon-mse {loss.item():.5f}  ({time.time()-t0:.0f}s)", flush=True)
    torch.save({"model": net.state_dict(), "K": K}, ckpt); print(f"saved {ckpt}")


def _fit(kx, true):
    A = np.vstack([kx, np.ones_like(kx)]).T; c = np.linalg.lstsq(A, true, rcond=None)[0]; return A @ c - true


@torch.no_grad()
def evaluate(n_eps=20, base=500, ckpt=CKPT, engaged=False):
    dev = get_device(); sd = torch.load(ckpt, map_location=dev)
    net = Transporter(K=sd["K"]).to(dev); net.load_state_dict(sd["model"]); net.eval()
    eps = _frames(n_eps, base, engaged_frac=1.0 if engaged else 0.0); KP, TANK = [], []
    for f, tanks in eps:
        x = torch.from_numpy(f)[:, None].to(dev)
        kp = torch.cat([net.keypoints(x[i:i+256]) for i in range(0, len(x), 256)]).cpu().numpy()
        KP.append(kp); TANK.append(tanks)
    KP = np.concatenate(KP); TANK = np.concatenate(TANK); K = KP.shape[1]
    print("=" * 72); print(f"TRANSPORTER(combat) keypoints vs TRUE tanks (eval-only), {len(KP)} frames, K={K}")
    used = set()
    for ti, name in enumerate(TANKS):
        tx, ty = TANK[:, ti, 0], TANK[:, ti, 1]; best = (None, 1e9)
        for k in range(K):
            if k in used:
                continue
            err = np.median(np.hypot(_fit(KP[:, k, 0], tx), _fit(KP[:, k, 1], ty)))
            if err < best[1]:
                best = (k, err)
        used.add(best[0]); print(f"  {name:9s} kp#{best[0]}  err {best[1]:5.1f}px")
    print("=" * 72)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(); p.add_argument("--train", action="store_true"); p.add_argument("--eval", action="store_true")
    p.add_argument("--steps", type=int, default=4000); p.add_argument("--K", type=int, default=8)
    p.add_argument("--engaged", action="store_true")     # train+eval the engaged+roam-mix detector (new ckpt)
    a = p.parse_args()
    ckpt = ENGAGED_CKPT if a.engaged else CKPT; ef = 0.5 if a.engaged else 0.0
    if a.train:
        train(steps=a.steps, K=a.K, engaged_frac=ef, ckpt=ckpt)
    if a.eval:
        evaluate(ckpt=ckpt, engaged=a.engaged)
