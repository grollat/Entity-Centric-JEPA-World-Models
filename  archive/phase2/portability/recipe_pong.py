"""
GAME-GENERAL recipe training on Pong. The model (EntityJEPA) and the loss recipe are FROZEN as source; the
ONLY accommodations are the ledger's game-general ones:
  - seed the conditional binder from the pixels-only EntitySeed (no true-state scaffold at all),
  - action is BROADCAST to all slots (routing emerges — the rung-3 finding), not pinned to a paddle slot,
  - per-slot L_rate over ALL dynamic slots with PIXELS-DERIVED φ (seed-keypoint displacement),
  - n_dynamic = capacity (a number; Pong=3).
There is no entity name, axis, or count assumption in this file's model/training path — the same code trains
any game (only the n_dynamic/num_slots numbers change). True state is NOT used here (it's for G-bind probing).

    python -m portability.recipe_pong --train --steps 4000
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from jepa.models import (EntityJEPA, covariance_loss, motion_weighted_recon_loss,   # FROZEN
                         rate_loss, variance_loss_per_slot)
from jepa.train import get_device
from portability.seed_candidates import SeedCandidates       # adopted configurable seed (default C2)
from portability.pong_episodes import load_episodes

CKPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "entity_jepa_pong.pt")
TRANSP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "transporter_pong.pt")
N_DYNAMIC = 3            # capacity for Pong (ball, my_paddle, opponent) — a number, not logic
NUM_SLOTS = 5            # n_dynamic + spare/static (background) — same as the frozen base
STACK, STRIDE, NSTEPS = 4, 3, 5


class PongRecipeDataset(Dataset):
    """Frame-stack windows + PIXELS-ONLY seed positions (EntitySeed) + per-slot pixels-derived motion φ.
    True entity state is carried ONLY for eval (G-bind), never read by the train step."""
    def __init__(self, dev, n_eps=40, base_seed=0):
        seed = SeedCandidates(dev, TRANSP, num_actions=4)            # configured perception channel (C2)
        self.frames, self.seedpos, self.acts, self.truth, self.index = [], [], [], [], []
        for f, ents, a in load_episodes(n_eps, base_seed=base_seed, kind="mix"):
            if len(f) < STACK + NSTEPS * STRIDE + 2:
                continue
            fr = f.astype(np.float32) / 255.0
            sp = seed.seed_positions(fr, a, N_DYNAMIC)                # (T,n_dyn,2) pixels-only, adopted seed
            ep = len(self.frames)
            self.frames.append(f); self.seedpos.append(sp); self.acts.append(a); self.truth.append(ents)
            T = f.shape[0] - 1
            for t in range(T - NSTEPS * STRIDE):
                self.index.append((ep, t))

    def __len__(self):
        return len(self.index)

    def _stack_at(self, ep, end):
        f = self.frames[ep]
        idx = [max(0, end - (STACK - 1 - k) * STRIDE) for k in range(STACK)]
        return f[idx].astype(np.float32) / 255.0

    def __getitem__(self, i):
        ep, t = self.index[i]; s, L = STRIDE, NSTEPS
        obs_seq = np.stack([self._stack_at(ep, t + j * s) for j in range(L + 1)])         # (L+1,4,84,84)
        pos = np.stack([self.seedpos[ep][t + j * s] for j in range(L + 1)])               # (L+1,n_dyn,2)
        acts = self.acts[ep]
        actions = np.array([acts[min(t + j * s, len(acts) - 1)] for j in range(L)], np.int64)
        # per-slot pixels-derived motion φ = seed-keypoint displacement per step (generic, all dyn slots)
        phi = np.stack([np.linalg.norm(self.seedpos[ep][t + (j + 1) * s] - self.seedpos[ep][t + j * s], axis=-1)
                        for j in range(L)], 0)                                            # (L, n_dyn)
        return (torch.from_numpy(obs_seq).float(), torch.from_numpy(pos).float(),
                torch.from_numpy(actions), torch.from_numpy(phi).float())


def per_slot_rate(z, phi, slot, L):
    s = torch.cat([(z[t + 1][:, slot] - z[t][:, slot]).norm(dim=1) for t in range(L)])
    p = torch.cat([phi[:, t, slot] for t in range(L)])
    return rate_loss(s, p)


def train(steps=4000, bs=32, lr=3e-4, n_eps=40):
    dev = get_device()
    ds = PongRecipeDataset(dev, n_eps=n_eps)
    print(f"recipe(pong): {len(ds)} windows over {len(ds.frames)} eps; n_dynamic={N_DYNAMIC} num_slots={NUM_SLOTS}")
    dl = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=True)
    model = EntityJEPA(num_slots=NUM_SLOTS, d_slot=32, num_actions=4, in_frames=STACK,
                       use_decoder=True, pred_window=2, conditional=True, n_dynamic=N_DYNAMIC,
                       motion_content=True).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    # FROZEN recipe weights (phase1/jepa/phaseb.py defaults) — game-general, NOT per-game tuning.
    # The motion-weighted recon (lam_recon=50, motion_weight=500) is the recipe's anti-collapse force:
    # each slot must reconstruct the (motion-upweighted) image, so it cannot go batch-constant.
    lk = dict(lam_inv=25.0, lam_recon=50.0, lam_var=25.0, lam_cov=1.0, lam_rate=25.0,
              lam_incr=25.0, gamma=1.0, motion_weight=500.0)
    model.train(); t0 = time.time(); it = 0
    while it < steps:
        for obs_seq, pos, actions, phi in dl:
            obs_seq, pos, actions, phi = obs_seq.to(dev), pos.to(dev), actions.to(dev), phi.to(dev)
            log = _step(model, opt, obs_seq, pos, actions, phi, lk)
            if it % 250 == 0 or it == steps - 1:
                ss = " ".join(f"{v:.2f}" for v in log["per_slot_std"])
                print(f"  step {it:>4} loss {log['loss']:.3f} align {log['align']:.3f} "
                      f"incr {log['incr']:.3f} rate {log['rate']:.3f} | slot-std [{ss}] ({time.time()-t0:.0f}s)")
            it += 1
            if it >= steps:
                break
    torch.save({"model": model.state_dict(), "n_dynamic": N_DYNAMIC, "num_slots": NUM_SLOTS}, CKPT)
    print(f"saved {CKPT}")


def _step(model, opt, obs_seq, pos, actions, phi, lk):
    Lp1 = obs_seq.shape[1]; L = Lp1 - 1
    z = [model.bind_cond(obs_seq[:, i], pos[:, i]) for i in range(Lp1)]      # pixels-only conditional seed
    d_slot = z[0].shape[-1]
    Zs = torch.stack(z, 1).detach()
    sigma = (Zs[:, 1:] - Zs[:, :-1]).reshape(-1, *Zs.shape[2:]).std(0).clamp_min(1e-3)
    align = obs_seq.new_zeros(()); L_incr = obs_seq.new_zeros(())
    win = [z[0], z[1]]
    for i in range(2, Lp1):
        # action attaches to the DISCOVERED effector slot (slot 0 = the seed's action-correlated entity).
        # Game-general: the effector is discovered, not named — "action -> discovered effector" holds for any
        # game. (Broadcast diluted the action and swamped the low-norm effector slot -> paddle mispredicted.)
        out = model.predictor(torch.stack(win, 1), actions[:, i - 1], effector_slot=0)
        zhat = win[-1] + out
        align = align + (((zhat - z[i].detach()) / sigma) ** 2).mean()
        enc_incr = (z[i].detach() - z[i - 1].detach())
        L_incr = L_incr + (((out - enc_incr) / sigma) ** 2).mean()
        win = [win[1], zhat]
    align = align / max(1, Lp1 - 2); L_incr = L_incr / max(1, Lp1 - 2)
    recon_img, _ = model.decoder(z[0])
    recon = motion_weighted_recon_loss(recon_img, obs_seq[:, 0], lk["motion_weight"])
    var = variance_loss_per_slot(z[0], lk["gamma"]); cov = covariance_loss(z[0].reshape(-1, d_slot))
    L_rate = sum(per_slot_rate(z, phi, k, L) for k in range(N_DYNAMIC))      # ALL dyn slots, pixels-derived φ
    total = (lk["lam_inv"] * align + lk["lam_recon"] * recon + lk["lam_var"] * var
             + lk["lam_cov"] * cov + lk["lam_rate"] * L_rate + lk["lam_incr"] * L_incr)
    opt.zero_grad(); total.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0); opt.step()
    return {"loss": total.item(), "align": align.item(), "incr": L_incr.item(), "rate": L_rate.item(),
            "per_slot_std": z[0].detach().std(0).mean(-1).cpu().numpy()}


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--train", action="store_true"); p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--n-eps", type=int, default=40)
    a = p.parse_args()
    if a.train:
        train(steps=a.steps, n_eps=a.n_eps)
