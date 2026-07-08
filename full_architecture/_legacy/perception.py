"""
FA perception front-end — the PERCEIVED seed (no oracle). Renders a frame, builds the M1 4-channel
representation, runs the trained Proposer, and returns a discrete SET of detections (position, presence,
appearance e). This REPLACES `config.role_slots` (which reads `g.info()`) on the deployed path for FA.2.5.

The Proposer is perception-only: trained self-supervised on renders (transport-recon + coverage), never on
oracle state. Per-game checkpoint (perception seed stays per-game per the audit). K=8 unordered keypoints;
role→slot ASSIGNMENT is a separate, game-general step (agency for the effector, motion salience for movers).
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (_ROOT, os.path.join(_ROOT, "phase0"), os.path.join(_ROOT, "phase1"), os.path.join(_ROOT, "phase2")):
    sys.path.insert(0, p)
from proposer import Proposer
from train_proposer import _chan                                  # RGB → M1 [L,RG,BY,magno] (identical to the WM's)
from softcolor import render_soft
from simulator import Renderer

HERE = os.path.dirname(os.path.abspath(__file__))
# per-game proposer checkpoint (perception seed is per-game per the audit). proposer.pt was trained on
# combat/pong/breakout; proposer_si.pt is SI-tuned. No pacman proposer yet (FA.3).
_PROP = {"pong": "proposer.pt", "breakout": "proposer.pt", "combat": "proposer.pt",
         "space_invaders": "proposer_si.pt", "pacman": "proposer_pacman.pt"}
_CACHE = {}


def load_proposer(game, dev):
    """Load (and cache) the trained Proposer for `game` onto `dev`. The checkpoint is per-game (`_PROP`), matching
    the audit's per-game perception seed. Cached by checkpoint filename so shared checkpoints load once."""
    key = _PROP.get(game, "proposer.pt")
    if key not in _CACHE:
        m = Proposer(K=8, C=128, in_ch=4).to(dev)
        m.load_state_dict(torch.load(os.path.join(_ROOT, "phase0", key), map_location=dev)["model"])
        m.eval(); _CACHE[key] = m
    return _CACHE[key]


@torch.no_grad()
def detect(game, m1, dev):
    """m1 (4,84,84) float M1 channels → (kp [-1,1] (K,2), presence (K,), e (K,e_dim)) — perceived, no oracle."""
    prop = load_proposer(game, dev)
    x = torch.from_numpy(m1[None].astype(np.float32)).to(dev)
    kp, pres, e, _ = prop.detect(x)
    return kp[0].cpu().numpy(), pres[0].cpu().numpy(), e[0].cpu().numpy()


@torch.no_grad()
def detect_batch(game, m1_stack, dev, chunk=256):
    """m1_stack (T,4,84,84) → (kp (T,K,2)[-1,1], pres (T,K)) — batched proposer (for offline data-gen)."""
    prop = load_proposer(game, dev); KPS, PRS = [], []
    for i in range(0, len(m1_stack), chunk):
        x = torch.from_numpy(m1_stack[i:i + chunk].astype(np.float32)).to(dev)
        kp, pres, _, _ = prop.detect(x); KPS.append(kp.cpu().numpy()); PRS.append(pres.cpu().numpy())
    return np.concatenate(KPS), np.concatenate(PRS)
