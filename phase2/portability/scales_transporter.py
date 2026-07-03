"""
Transporter on the scale-isolating ScalesCore (for OBSERVED geometry in adaptive-layer Stage A): keypoints
give Δ_k (nearest-neighbour spacing) and the softmax-heatmap spread gives s_k (entity extent). Frozen
Transporter class, scales-frame feed. K=4 (2 entities + spares).

    python -m portability.scales_transporter --train --steps 2500
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from jepa.transporter import Transporter, spatial_softmax
from jepa.train import get_device
from sim import Renderer
from sim.scales import ScalesCore

CKPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "transporter_scales.pt")
W, H = 200.0, 240.0


def episode(seed, n=80):
    g = ScalesCore(); g.reset(int(seed)); r = Renderer(g, 84, 84, grayscale=True)
    fr, tru = [], []
    for t in range(n):
        fr.append(r.render().astype(np.float32) / 255.0)
        e = {x.name: x for x in g.info()["entities"]}
        tru.append([[e["big"].x, e["big"].y], [e["small"].x, e["small"].y]]); g.step(0)
    return np.array(fr), np.array(tru, np.float32)


def _frames(n_eps, base=0):
    return [episode(base + i) for i in range(n_eps)]


def train(steps=2500, bs=32, K=4, lr=1e-3, dmax=4):
    dev = get_device(); eps = _frames(40)
    print(f"transporter(scales): {len(eps)} eps, {sum(len(e[0]) for e in eps)} frames, K={K}")
    net = Transporter(K=K).to(dev); opt = torch.optim.Adam(net.parameters(), lr=lr)
    rng = np.random.default_rng(0); net.train(); t0 = time.time()
    for it in range(steps):
        xs, xt = [], []
        for _ in range(bs):
            f, _t = eps[rng.integers(len(eps))]; t = rng.integers(0, len(f) - dmax - 1); d = rng.integers(1, dmax + 1)
            xs.append(f[t]); xt.append(f[t + d])
        xs = torch.from_numpy(np.stack(xs))[:, None].to(dev); xt = torch.from_numpy(np.stack(xt))[:, None].to(dev)
        recon, _ = net(xs, xt); loss = F.mse_loss(recon, xt)
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 250 == 0 or it == steps - 1:
            print(f"  step {it:>4} recon-mse {loss.item():.5f} ({time.time()-t0:.0f}s)", flush=True)
    torch.save({"model": net.state_dict(), "K": K}, CKPT); print(f"saved {CKPT}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(); p.add_argument("--train", action="store_true"); p.add_argument("--steps", type=int, default=2500)
    a = p.parse_args()
    if a.train:
        train(steps=a.steps)
