"""
Stage-1 self-supervised training of the Stage-A proposer on ALL 3 games (soft-colour → M1 channels).
Objective: TRANSPORT RECONSTRUCTION of luminance, MOTION-SALIENCY-weighted (R5 — upweight moving pixels so
tiny/rare movers, esp. Combat shells, get a keypoint) + a light presence-variance anti-collapse term.
ONE backbone, ONE objective, no per-game branch. Frames: phase2 unified sim + render_soft + m1.opponent.

    python train_proposer.py            # train + save proposer.pt
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2"))
from sim import GAMES, Renderer, NOOP, FIRE, UP, DOWN, LEFT, RIGHT
from softcolor import render_soft
import m1_opponency as m1
from proposer import Proposer

HERE = os.path.dirname(os.path.abspath(__file__)); CKPT = os.path.join(HERE, "proposer.pt")
GAP = 3; ACTS = {"combat": [UP, UP, LEFT, RIGHT, FIRE, NOOP], "pong": [UP, DOWN, NOOP], "breakout": [LEFT, RIGHT, FIRE, NOOP],
                 "space_invaders": [LEFT, RIGHT, FIRE, NOOP], "pacman": [UP, DOWN, LEFT, RIGHT, NOOP]}


def _chan(rgb, Lprev):
    """RGB (84,84,3) → (4,84,84) [L, RG, BY, motion] normalized ~[0,1]; also returns this frame's L."""
    opp = m1.opponent(rgb); L = opp[..., 0]
    motion = np.abs(L - Lprev) if Lprev is not None else np.zeros_like(L)
    ch = np.stack([L / 255.0, (opp[..., 1] + 128) / 256.0, (opp[..., 2] + 128) / 256.0, np.clip(motion / 128.0, 0, 1)])
    return ch.astype(np.float32), L


def _episode_channels(game_name, seed, steps=80):
    g = GAMES[game_name](); g.reset(seed); rng = np.random.default_rng(seed); acts = ACTS[game_name]
    chans, lums = [], []; Lprev = None
    for t in range(steps):
        rgb = render_soft(g, Renderer); ch, L = _chan(rgb, Lprev); chans.append(ch); lums.append(L / 255.0); Lprev = L
        _, _, done = g.step(int(rng.choice(acts)))
        if done:
            g.reset(seed + 10000 + t)
    return np.array(chans, np.float32), np.array(lums, np.float32)


class ClipSet(Dataset):
    def __init__(self, n_eps=18, games=("combat", "pong", "breakout")):
        self.X, self.Lum, self.Static, self.idx = [], [], [], []
        for gi, gname in enumerate(games):
            for ep in range(n_eps):
                ch, lum = _episode_channels(gname, 1000 * gi + ep)
                # STATIC chroma field (the temporal median) — bricks/walls persist, entities move out. Subtracted
                # from the chroma evidence so the appearance channel covers ENTITIES, not the static field.
                chroma = np.abs(ch[:, 1] - 0.5) + np.abs(ch[:, 2] - 0.5)        # (T,84,84)
                static = np.median(chroma, axis=0).astype(np.float32)
                e = len(self.X); self.X.append(ch); self.Lum.append(lum); self.Static.append(static)
                for t in range(len(ch) - GAP):
                    self.idx.append((e, t))
        print(f"proposer dataset: {len(self.idx)} (src,tgt) pairs over {len(self.X)} eps (3 games)", flush=True)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        e, t = self.idx[i]
        xs = torch.from_numpy(self.X[e][t]); xt = torch.from_numpy(self.X[e][t + GAP])
        lum_t = torch.from_numpy(self.Lum[e][t + GAP])[None]
        # motion-saliency weight: upweight recon where luminance CHANGES (movers, R5) — but MODERATELY: a huge
        # weight collapses all keypoints onto the single biggest motion blob (diagnosed). 30× covers shells
        # without starving the static entities; keypoint SEPARATION (in the loss) prevents spatial collapse.
        mw = np.abs(self.Lum[e][t + GAP] - self.Lum[e][t])
        mw = 1.0 + 30.0 * mw / (mw.max() + 1e-6)
        return (xs, xt, lum_t, torch.from_numpy(mw.astype(np.float32))[None],
                torch.from_numpy(self.Static[e])[None])


def train(steps=2500, games=("combat", "pong", "breakout"), ckpt=CKPT):
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dl = DataLoader(ClipSet(games=games), batch_size=32, shuffle=True, drop_last=True)
    m = Proposer(K=8, C=128, in_ch=4).to(dev); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    m.train(); it = 0; t0 = time.time()
    while it < steps:
        for xs, xt, lum_t, mw, static in dl:
            xs, xt, lum_t, mw, static = xs.to(dev), xt.to(dev), lum_t.to(dev), mw.to(dev), static.to(dev)
            recon, kt = m(xs, xt)
            rl = (mw * (recon - lum_t) ** 2).sum() / mw.sum()             # motion-weighted transport recon
            _, pres, _, _ = m.detect(xt)
            anti = F.relu(0.05 - pres.std(0)).mean()                      # presence anti-collapse (slots differ)
            # keypoint SEPARATION (anti-collapse) — reduced now that coverage pulls keypoints to evidence (high
            # separation also forces keypoints onto background = spurious, the diagnosed pong/breakout problem).
            D = torch.cdist(kt, kt)
            off = D + torch.eye(kt.shape[1], device=kt.device)[None] * 9.0
            sep = F.relu(0.25 - off).mean()
            # EVIDENCE per 21×21 cell = MOTION (magno, movers) OR CHROMA (parvo, STILL entities). The diagnostic:
            # 100% of misses were STILL → motion-coverage alone can't cover them; the appearance/chroma term does.
            mwd = F.avg_pool2d(mw, 4).flatten(2).squeeze(1)               # (B,441) motion (1+30·|ΔL|)
            # NOTE: static-field (temporal-median) chroma subtraction was tried + REVERTED — it removed STILL
            # ENTITIES (opponent/paddle that barely move over an episode) along with the field, dropping Pong/
            # Breakout coverage 99→67% / 100→64%. The still-entity-vs-static-field split has no clean label-free
            # resolution (phase-2 finding). Keep raw chroma; breakout brick-spurious is left for Stage-2 association.
            chroma = (xt[:, 1:3] - 0.5).abs().sum(1, keepdim=True)        # (B,1,84,84) chroma magnitude (RG,BY)
            chd = F.avg_pool2d(chroma, 4).flatten(2).squeeze(1)          # (B,441) chroma per cell
            ev = F.relu(mwd - 1.5) + 8.0 * F.relu(chd - 0.05)            # FULL motion ∪ chroma evidence (for spur)
            evn = ev / (ev.amax(1, keepdim=True) + 1e-6)                 # per-sample normalized [0,1] (spur uses this)
            # R5 PER-REGION NORMALIZATION via MOTION-DOMINANT coverage. Plain magnitude-weighting let a dense FIELD
            # (24-alien block / brick wall) dominate the coverage gradient by cell COUNT and pull every keypoint onto
            # it, starving the isolated continuants. Fix: gate coverage on MOTION-DOMINANT evidence (chroma ×2 not
            # ×8) — the continuants are motion-salient (ship/bullet/bomb 27-34% of max-motion vs the field's 13%),
            # the field is chroma-salient — then a soft gate at the continuant/field gap (chroma keeps full weight in
            # `spur` for still-entity validation). Cost (banked): demotes SLOW chroma-only continuants in field-light
            # games (breakout paddle 100→70, pong opponent 84→74) — the "still entity needs chroma" finding; hence
            # proposer.pt (validated games) is kept SEPARATE from this SI-tuned proposer_si.pt.
            # DENSITY-NORMALIZED unification (÷ local density) was TRIED + REVERTED: it rewards ANY isolated evidence
            # incl. background-noise specks → keypoints chase noise (spurious 70%, SI ship/bullet collapse). Negative.
            ev_cov = F.relu(mwd - 1.5) + 2.0 * F.relu(chd - 0.05)        # motion-dominant evidence for COVERAGE
            evcn = ev_cov / (ev_cov.amax(1, keepdim=True) + 1e-6)
            evw = torch.sigmoid((evcn - 0.5) / 0.06)                     # gate: motion-salient continuant > slow field
            gy, gx = torch.meshgrid(torch.linspace(-1, 1, 21, device=dev), torch.linspace(-1, 1, 21, device=dev), indexing="ij")
            cells = torch.stack([gx.reshape(-1), gy.reshape(-1)], -1)[None].expand(kt.shape[0], -1, -1)  # (B,441,2)
            mind = torch.cdist(cells, kt).min(-1).values                 # (B,441) nearest keypoint per cell
            cover = (evw * mind).sum() / (evw.sum() + 1e-6)             # spatial covering of every significant cell
            # SPURIOUS (item 3): a present keypoint must be backed by EVIDENCE — penalize presence where the
            # keypoint sits on no motion-or-chroma (the K≫entities extras firing on background).
            ev_at_kp = F.grid_sample(evn.reshape(-1, 1, 21, 21), kt[:, :, None, :], align_corners=True).squeeze(-1).squeeze(1)  # (B,K)
            spur = (pres * F.relu(0.15 - ev_at_kp)).mean()
            loss = rl + 0.1 * anti + 0.2 * sep + 2.0 * cover + 1.0 * spur
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 10.0); opt.step()
            if it % 250 == 0:
                print(f"  step {it} recon {rl.item():.4f} presΣ {pres.mean().item():.2f} ({time.time()-t0:.0f}s)", flush=True)
            it += 1
            if it >= steps:
                break
    torch.save({"model": m.state_dict()}, ckpt); print(f"saved {ckpt} ({time.time()-t0:.0f}s)", flush=True)
    return m


if __name__ == "__main__":
    train()
