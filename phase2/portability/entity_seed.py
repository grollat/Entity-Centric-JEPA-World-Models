"""
EntitySeed — a GAME-GENERAL, pixels-only seed for the conditional binder. No game-specific code: no entity
names, no axis assumption, no hardcoded entity count, no action-meaning encoding. The SAME code seeds Pong,
Space Invaders, Combat — only the capacity `n_seed` (a number) changes.

Mechanism (all generic):
  1. Transporter keypoints (T,K,2) in [-1,1] over the frame  — unsupervised, pixels-only.
  2. EFFECTOR = the keypoint whose per-frame 2D displacement is most PREDICTABLE from the action
     (R² of one-hot(action) -> displacement). Makes no assumption about which action means what, or which
     axis the effector moves on. Any action game has an effector; this finds it.
  3. The remaining slots = the top movers by motion salience (mean displacement norm). Static/background
     keypoints (walls) fall out by having ~0 salience.
  4. Per-episode channel identity is latched once (Transporter channels are per-detector stable), so slot k
     reads the same physical thing every frame — slot-identity consistency without naming or matching.

The binder's position convention IS the keypoint convention ([-1,1] over the 84 frame, the grid_sample
space), so there is NO per-game calibration step. Output: seed (T, n_seed, 2); slot 0 = effector.
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from jepa.transporter import Transporter            # FROZEN class, reused


class EntitySeed:
    def __init__(self, dev, ckpt, num_actions=4):
        sd = torch.load(ckpt, map_location=dev)
        self.net = Transporter(K=sd["K"]).to(dev); self.net.load_state_dict(sd["model"]); self.net.eval()
        self.dev = dev; self.K = sd["K"]; self.num_actions = num_actions

    @torch.no_grad()
    def keypoints(self, frames):
        """frames (T,84,84) in [0,1] -> (T,K,2) in [-1,1]."""
        x = torch.from_numpy(frames.astype(np.float32))[:, None].to(self.dev)
        out = [self.net.keypoints(x[i:i + 256]).cpu().numpy() for i in range(0, len(x), 256)]
        return np.concatenate(out)

    def _effector_channel(self, kp, actions):
        """argmax over channels of R²(one-hot(action) -> 2D displacement). Game-agnostic: no action meaning,
        no axis preference."""
        disp = np.diff(kp, axis=0)                                  # (T-1,K,2)
        a = np.asarray(actions[:disp.shape[0]], int)
        oh = np.eye(self.num_actions, dtype=np.float32)[a]          # (T-1, A)
        oh = oh - oh.mean(0, keepdims=True)
        r2 = np.zeros(self.K)
        for k in range(self.K):
            y = disp[:, k, :] - disp[:, k, :].mean(0, keepdims=True)  # (T-1,2)
            tot = (y ** 2).sum() + 1e-8
            # least-squares predict y from oh; explained variance
            coef, *_ = np.linalg.lstsq(oh, y, rcond=None)
            res = ((y - oh @ coef) ** 2).sum()
            r2[k] = 1.0 - res / tot
        return int(np.argmax(r2)), r2

    def _salience(self, kp):
        return np.mean(np.linalg.norm(np.diff(kp, axis=0), axis=-1), axis=0)   # (K,) mean motion

    def channels(self, frames, actions, n_seed):
        """Latch the n_seed channels for an episode: effector first, then top movers. Returns the channel
        indices + diagnostics (no names)."""
        kp = self.keypoints(frames)
        eff, r2 = self._effector_channel(kp, actions)
        sal = self._salience(kp)
        rest = [c for c in range(self.K) if c != eff]
        rest.sort(key=lambda c: sal[c], reverse=True)
        chans = [eff] + rest[:n_seed - 1]
        return chans, dict(effector=eff, r2=r2, salience=sal, kp=kp)

    def seed_positions(self, frames, actions, n_seed):
        """frames (T,84,84) [0,1], actions (T,) -> seed (T,n_seed,2) in binder-norm [-1,1]; slot0=effector."""
        chans, diag = self.channels(frames, actions, n_seed)
        return diag["kp"][:, chans, :].astype(np.float32), chans, diag
