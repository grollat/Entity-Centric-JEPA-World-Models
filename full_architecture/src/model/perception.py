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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))    # src/ is the single self-contained root
from proposer import Proposer
from train_proposer import _chan                                  # RGB → M1 [L,RG,BY,magno] (identical to the WM's)
from softcolor import render_soft
from simulator import Renderer

HERE = os.path.dirname(os.path.abspath(__file__))
# CROSS-GAME: ONE proposer (K=16) for every game — trained on all 5 (incl. colour-distinct pacman ghosts).
# Replaces the old per-game trio (proposer.pt combat/pong/breakout · proposer_si.pt · proposer_pacman.pt).
PROP_K = 16
_PROP = {g: "proposer_unified.pt" for g in ("pong", "breakout", "combat", "space_invaders", "pacman")}
_CACHE = {}


def load_proposer(game, dev):
    """Load (and cache) the trained Proposer for `game` onto `dev`. The checkpoint is per-game (`_PROP`), matching
    the audit's per-game perception seed. Cached by checkpoint filename so shared checkpoints load once.
    game : str — game name in {pong,breakout,combat,space_invaders,pacman}; selects the checkpoint via `_PROP`.
    dev : str|torch.device — device the model is moved to and weights are mapped onto.
    returns : Proposer — the eval-mode model (K=8,C=128,in_ch=4), cached by checkpoint filename in `_CACHE`."""
    key = _PROP.get(game, "proposer_unified.pt")
    if key not in _CACHE:
        m = Proposer(K=PROP_K, C=128, in_ch=4).to(dev)
        m.load_state_dict(torch.load(os.path.join(HERE, "checkpoints", key), map_location=dev)["model"])
        m.eval(); _CACHE[key] = m
    return _CACHE[key]


@torch.no_grad()
def detect(game, m1, dev):
    """m1 (4,84,84) float M1 channels → (kp [-1,1] (K,2), presence (K,), e (K,e_dim)) — perceived, no oracle.
    game : str — game name; selects/loads the per-game Proposer checkpoint.
    m1 : ndarray (4,84,84) float — one frame's M1 [L,RG,BY,motion] channels (batched to (1,4,84,84) internally).
    dev : str|torch.device — device to run inference on.
    returns : (kp, presence, e) — kp (K,2) keypoints in [-1,1]; presence (K,) objectness; e (K,e_dim) appearance,
              all numpy for the single frame."""
    prop = load_proposer(game, dev)
    x = torch.from_numpy(m1[None].astype(np.float32)).to(dev)
    kp, pres, e, _ = prop.detect(x)
    return kp[0].cpu().numpy(), pres[0].cpu().numpy(), e[0].cpu().numpy()


@torch.no_grad()
def detect_batch(game, m1_stack, dev, chunk=256):
    """m1_stack (T,4,84,84) → (kp (T,K,2)[-1,1], pres (T,K)) — batched proposer (for offline data-gen).
    game : str — game name; selects/loads the per-game Proposer checkpoint.
    m1_stack : ndarray (T,4,84,84) float — T frames of M1 channels to run in one pass.
    dev : str|torch.device — inference device.
    chunk : int — max frames per forward pass (loop stride) to cap memory; default 256.
    returns : (kp, pres) — kp (T,K,2) keypoints in [-1,1], pres (T,K) presence; numpy, concatenated over chunks
              (appearance e is discarded here)."""
    prop = load_proposer(game, dev); KPS, PRS = [], []
    for i in range(0, len(m1_stack), chunk):
        x = torch.from_numpy(m1_stack[i:i + chunk].astype(np.float32)).to(dev)
        kp, pres, _, _ = prop.detect(x); KPS.append(kp.cpu().numpy()); PRS.append(pres.cpu().numpy())
    return np.concatenate(KPS), np.concatenate(PRS)
