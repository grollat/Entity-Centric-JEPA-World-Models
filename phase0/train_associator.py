"""
Stage-2 training: the learned associator on the FROZEN Stage-A proposer's detection sequences (all 3 games).
Self-supervised: forward-backward CYCLE-CONSISTENCY + contrastive re-id (no labels). The proposer emits K=8
keypoints/frame (p, e); the associator learns to bind them into temporally-stable tracks across bounces/crossings.

    python train_associator.py
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2"))
from sim import GAMES, Renderer
from softcolor import render_soft
from proposer import Proposer
from train_proposer import _chan, ACTS
from associator import Associator

HERE = os.path.dirname(os.path.abspath(__file__)); CKPT = os.path.join(HERE, "associator.pt")
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
L = 6                         # clip window for cycle-consistency


@torch.no_grad()
def _detect_episode(prop, game_name, seed, steps=70):
    g = GAMES[game_name](); g.reset(seed); rng = np.random.default_rng(seed); acts = ACTS[game_name]
    chans = []; Lprev = None
    for t in range(steps):
        rgb = render_soft(g, Renderer); ch, Lc = _chan(rgb, Lprev); Lprev = Lc; chans.append(ch)
        _, _, done = g.step(int(rng.choice(acts)))
        if done:
            g.reset(seed + 9000 + t)
    x = torch.from_numpy(np.array(chans, np.float32)).to(dev)            # (T,4,84,84)
    kp, pres, e, _ = prop.detect(x)                                     # (T,K,2),(T,K),(T,K,e)
    return kp.cpu().numpy(), e.cpu().numpy()                             # positions [-1,1], embeddings


def build(prop, n_eps=14, games=("combat", "pong", "breakout")):
    seqs = []                                                            # each: (kp (T,K,2), e (T,K,E))
    for gi, gname in enumerate(games):
        for ep in range(n_eps):
            kp, e = _detect_episode(prop, gname, 7000 * gi + ep)
            if len(kp) > L:
                seqs.append((kp, e))
    print(f"associator data: {len(seqs)} episodes (3 games)", flush=True)
    return seqs


def train(steps=1500, bs=16, games=("combat", "pong", "breakout"), prop_ckpt="proposer.pt", ckpt=CKPT):
    prop = Proposer(K=8, C=128, in_ch=4).to(dev)
    prop.load_state_dict(torch.load(os.path.join(HERE, prop_ckpt), map_location=dev)["model"]); prop.eval()
    seqs = build(prop, games=games)
    assoc = Associator(K=8, e_dim=16).to(dev); opt = torch.optim.Adam(assoc.parameters(), lr=2e-3)
    rng = np.random.default_rng(0); t0 = time.time()
    for it in range(steps):
        dp_w, de_w = [], []                                             # build a batch of L-length clips
        for _ in range(bs):
            kp, e = seqs[rng.integers(len(seqs))]; t = rng.integers(0, len(kp) - L)
            dp_w.append(kp[t:t + L]); de_w.append(e[t:t + L])
        dp = torch.from_numpy(np.array(dp_w)).float().to(dev).permute(1, 0, 2, 3)   # (L,B,K,2)
        de = torch.from_numpy(np.array(de_w)).float().to(dev).permute(1, 0, 2, 3)   # (L,B,K,E)
        cyc, reid = assoc.cycle_loss([dp[i] for i in range(L)], [de[i] for i in range(L)])
        loss = cyc + 0.5 * reid
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(assoc.parameters(), 5.0); opt.step()
        if it % 150 == 0:
            print(f"  step {it} cycle {cyc.item():.3f} reid {reid.item():.3f} w_p {assoc.log_wp.exp().item():.2f} "
                  f"w_e {assoc.log_we.exp().item():.2f} ({time.time()-t0:.0f}s)", flush=True)
    torch.save({"model": assoc.state_dict()}, ckpt); print(f"saved {ckpt} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    train()
