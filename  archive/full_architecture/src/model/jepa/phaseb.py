"""
Phase B — entity dynamics with the conditional-slot SCAFFOLD (answers the
thesis's central question: does the entity world model work when binding is
given?).

B1 (this file's default): seed the dynamic slots (ball=slot0, paddle=slot1) from
the sim's TRUE positions EVERY frame — the strongest scaffold, breaking the
constant-attention collapse by construction (the slot query is input-dependent).
Static slots (bricks, boundary, spare) are learned. Action attaches to the
paddle slot. Per-slot L_rate (ε-floored) forbids the ball slot from going
constant *during* rollout, not just at init.

True positions are a training SCAFFOLD + eval signal, never a model observation
(obs stays pixels). The ladder is B1 (per-frame seed) -> B2 (first-frame seed)
-> C (no seed = emergence); stop-and-report after B1.

Metrics are PER-SLOT throughout (global aggregates get swamped by the static
majority — the lesson from Phase A).

  python -m jepa.phaseb --smoke
  python -m jepa.phaseb --records "data/records,data/records_rand" --limit 20 --steps 2000
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.models import (EntityJEPA, covariance_loss,        # noqa: E402
                         motion_weighted_recon_loss, rate_loss,
                         variance_loss_per_slot)
from jepa.data import _replay_single_frames, load_records    # noqa: E402
from jepa.train import get_device, _save_ckpt                # noqa: E402

BALL_SLOT, PADDLE_SLOT = 0, 1


class PhaseBDataset(Dataset):
    """Windows of frame-stacks + per-frame TRUE positions (for seeding) + per-slot
    motion φ (ball/paddle displacement, for per-slot L_rate)."""
    def __init__(self, records, stride=3, n_steps=5, stack=4, W=200.0, H=240.0):
        self.stride, self.L, self.stack, self.W, self.H = stride, n_steps, stack, W, H
        from jepa.motion import BlobTrack
        bt = BlobTrack()
        self.frames, self.ballpos, self.padpos, self.bcent, self.states, self.actions, self.index = \
            [], [], [], [], [], [], []
        for ep, rec in enumerate(records):
            f, s = _replay_single_frames(rec)
            py = rec.config.get("paddle_y", 220.0)
            ball = np.array([[st["ball"]["x"], st["ball"]["y"]] for st in s], np.float32)
            pad = np.array([[st["paddle"]["x"], py] for st in s], np.float32)
            # blob-track ball centroid per frame (pixel-derived; for the velocity target)
            cent = np.stack([bt.centroid(fr) if bt.centroid(fr) is not None
                             else np.array([np.nan, np.nan], np.float32) for fr in f])
            self.frames.append(f); self.ballpos.append(ball); self.padpos.append(pad)
            self.bcent.append(cent)
            self.states.append(s); self.actions.append(rec.actions)
            T = f.shape[0] - 1
            for t in range(T - n_steps * stride):
                self.index.append((ep, t))

    def __len__(self):
        return len(self.index)

    def _stack_at(self, ep, end):
        f = self.frames[ep]
        idx = [max(0, end - (self.stack - 1 - k) * self.stride) for k in range(self.stack)]
        return f[idx].astype(np.float32) / 255.0

    def _norm(self, xy):                       # -> [-1,1]
        return np.array([xy[0] / self.W * 2 - 1, xy[1] / self.H * 2 - 1], np.float32)

    def __getitem__(self, i):
        ep, t = self.index[i]; s = self.stride; L = self.L
        obs_seq = np.stack([self._stack_at(ep, t + j * s) for j in range(L + 1)])
        pos = np.stack([np.stack([self._norm(self.ballpos[ep][t + j * s]),
                                  self._norm(self.padpos[ep][t + j * s])])
                        for j in range(L + 1)])                      # (L+1,2,2)
        acts = self.actions[ep]
        actions = np.array([acts[min(t + j * s, len(acts) - 1)] for j in range(L)], np.int64)
        # per-slot motion: ball & paddle displacement per step (true, scaffold scale)
        phi_ball = np.array([np.hypot(*(self.ballpos[ep][t + (j + 1) * s] - self.ballpos[ep][t + j * s]))
                             for j in range(L)], np.float32)
        phi_pad = np.array([abs(self.padpos[ep][t + (j + 1) * s][0] - self.padpos[ep][t + j * s][0])
                            for j in range(L)], np.float32)
        # blob-track ball VELOCITY vector per step (pixel-derived, normalized) — the
        # dense direct-velocity target. NaN (ball not found) -> 0, masked downstream.
        cent = self.bcent[ep]
        bvel = np.zeros((L, 2), np.float32); bvmask = np.zeros(L, np.float32)
        for j in range(L):
            c0, c1 = cent[t + j * s], cent[t + (j + 1) * s]
            if np.isfinite(c0).all() and np.isfinite(c1).all():
                bvel[j] = (c1 - c0) / 84.0 * 2          # normalized velocity (84px frame)
                bvmask[j] = 1.0
        st = self.states[ep][t]
        ball = np.array([st["ball"]["x"], st["ball"]["y"], st["ball"]["vx"], st["ball"]["vy"]], np.float32)
        paddle = np.array([st["paddle"]["x"], st["paddle"]["vx"]], np.float32)
        return (torch.from_numpy(obs_seq), torch.from_numpy(pos), torch.from_numpy(actions),
                torch.from_numpy(phi_ball), torch.from_numpy(phi_pad),
                torch.from_numpy(bvel), torch.from_numpy(bvmask),
                torch.from_numpy(ball), torch.from_numpy(paddle))


def per_slot_rate(z, phi, slot, L):
    s = torch.cat([(z[t + 1][:, slot] - z[t][:, slot]).norm(dim=1) for t in range(L)])
    p = torch.cat([phi[:, t] for t in range(L)])
    return rate_loss(s, p)


def phaseb_train_step(model, opt, obs_seq, pos, actions, phi_ball, phi_pad, lk,
                      bvel=None, bvmask=None):
    B, Lp1 = obs_seq.shape[0], obs_seq.shape[1]
    L = Lp1 - 1
    # B1: per-frame conditional seeding from true positions
    z = [model.bind_cond(obs_seq[:, i], pos[:, i]) for i in range(Lp1)]
    d_slot = z[0].shape[-1]

    # --- multi-step align (whitened); action on the PADDLE slot ---
    Zs = torch.stack(z, 1).detach()
    sigma = (Zs[:, 1:] - Zs[:, :-1]).reshape(-1, *Zs.shape[2:]).std(0).clamp_min(1e-3)
    align = obs_seq.new_zeros(()); vground = obs_seq.new_zeros(()); L_incr = obs_seq.new_zeros(())
    if model.second_order:
        # explicit velocity state: seed v0 from the (scaffold) tracked velocity, roll
        # x<-x+v, v<-v+Δv. Re-ground carried v against encoder-observed velocity so
        # open-loop integration can't drift (the N+2 risk).
        vseed = pos[:, 1] - pos[:, 0]                  # true velocity at seed (B,n_dyn,2)
        xs, vs = model.roll([z[0]], [actions[:, i] for i in range(L)], L,
                            vseed=vseed, effector_slot=PADDLE_SLOT, return_v=True)
        for i in range(1, Lp1):
            align = align + (((xs[i] - z[i].detach()) / sigma) ** 2).mean()
            enc_vel = (z[i].detach() - z[i - 1].detach())
            vground = vground + ((vs[i] - enc_vel) ** 2).mean()
        align = align / L; vground = vground / L
    else:
        win = [z[0], z[1]]; vhat_ball = []
        for i in range(2, Lp1):
            out = model.predictor(torch.stack(win, 1), actions[:, i - 1], effector_slot=PADDLE_SLOT)
            zhat = win[-1] + out
            align = align + (((zhat - z[i].detach()) / sigma) ** 2).mean()      # position (on-manifold)
            # whitened-increment matching: the predictor's FULL d_slot increment must
            # equal the encoder increment (velocity) — the exact quantity the readability
            # probe reads, in its full space. Directly targets the slot-difference rot.
            enc_incr = (z[i].detach() - z[i - 1].detach())
            L_incr = L_incr + (((out - enc_incr) / sigma) ** 2).mean()
            vhat_ball.append(out[:, BALL_SLOT])          # predicted ball increment (step i-1 -> i)
            win = [win[1], zhat]
        align = align / max(1, Lp1 - 2); L_incr = L_incr / max(1, Lp1 - 2)

    # --- G0: direct dense-velocity supervision (whitened) on the predicted increment ---
    L_vel = obs_seq.new_zeros(())
    if model.direct_velocity and bvel is not None and not model.second_order:
        sigv = bvel.reshape(-1, 2).std(0).clamp_min(1e-3)        # per-dim temporal std (2D)
        nterm = 0.0
        for k, i in enumerate(range(2, Lp1)):
            pv = model.vel_head(vhat_ball[k])                    # (B,2)
            tgt = bvel[:, i - 1]; msk = bvmask[:, i - 1]         # blob vel for step (i-1)->i
            err = (((pv - tgt) / sigv) ** 2).mean(1)             # (B,)
            L_vel = L_vel + (err * msk).sum() / msk.sum().clamp_min(1.0)
            nterm += 1
        L_vel = L_vel / max(1.0, nterm)

    # --- recon (motion-weighted) on z_0 ---
    recon_img, _ = model.decoder(z[0])
    recon = motion_weighted_recon_loss(recon_img, obs_seq[:, 0], lk["motion_weight"])

    # --- per-slot VICReg variance + pooled covariance ---
    var = variance_loss_per_slot(z[0], lk["gamma"])
    cov = covariance_loss(z[0].reshape(-1, d_slot))

    # --- per-slot L_rate: ball-slot tracks ball motion, paddle-slot tracks paddle ---
    L_rate = per_slot_rate(z, phi_ball, BALL_SLOT, L) + per_slot_rate(z, phi_pad, PADDLE_SLOT, L)

    total = (lk["lam_inv"] * align + lk["lam_recon"] * recon + lk["lam_var"] * var
             + lk["lam_cov"] * cov + lk["lam_rate"] * L_rate
             + lk.get("lam_vground", 0.0) * vground + lk.get("lam_vel", 0.0) * L_vel
             + lk.get("lam_incr", 0.0) * L_incr)
    opt.zero_grad(); total.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
    opt.step()
    # per-slot within-slot std (honest, per the Phase-A lesson)
    per_slot_std = z[0].detach().std(0).mean(-1).cpu().numpy()   # (K,)
    return {"loss": total.item(), "align": align.item(), "recon": recon.item(),
            "incr": float(L_incr), "vel": float(L_vel), "vground": float(vground),
            "var": var.item(), "cov": cov.item(), "rate": L_rate.item(),
            "std_ball": float(per_slot_std[BALL_SLOT]),
            "std_pad": float(per_slot_std[PADDLE_SLOT]),
            "std_min": float(per_slot_std.min()), "std_max": float(per_slot_std.max())}


def smoke():
    dev = get_device()
    m = EntityJEPA(num_slots=5, d_slot=32, use_decoder=True, pred_window=2,
                   conditional=True, n_dynamic=2, direct_velocity=True).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=3e-4)
    B, L = 4, 5
    obs = torch.rand(B, L + 1, 4, 84, 84, device=dev)
    pos = torch.rand(B, L + 1, 2, 2, device=dev) * 2 - 1
    acts = torch.randint(0, 4, (B, L), device=dev)
    pb, pp = torch.rand(B, L, device=dev), torch.rand(B, L, device=dev)
    bvel = torch.randn(B, L, 2, device=dev) * 0.05; bvmask = torch.ones(B, L, device=dev)
    lk = dict(lam_inv=25, lam_recon=50, lam_var=25, lam_cov=1, lam_rate=25,
              motion_weight=500, gamma=1.0, lam_vel=25)
    parts = phaseb_train_step(m, opt, obs, pos, acts, pb, pp, lk, bvel=bvel, bvmask=bvmask)
    assert m.bind_cond(obs[:, 0], pos[:, 0]).shape == (B, 5, 32)
    print(f"phaseB smoke OK on {dev}:", {k: round(v, 4) for k, v in parts.items()})


def train(records_dir, steps=2000, batch=48, lr=3e-4, num_slots=5, d_slot=32,
          stride=3, n_steps=5, limit=None, lam_inv=25.0, lam_recon=50.0,
          lam_rate=25.0, motion_weight=500.0, gamma=1.0, tau=0.15, motion_content=False,
          second_order=False, lam_vground=5.0, direct_velocity=False, lam_vel=25.0,
          lam_incr=25.0,
          log_every=100, ckpt_every=500, save="jepa/entity_jepa_phaseB1.pt", resume=False):
    dev = get_device()
    print(f"device={dev}; building Phase-B dataset (stride={stride}, n_steps={n_steps}, tau={tau}) ...")
    ds = PhaseBDataset(load_records(records_dir, limit), stride=stride, n_steps=n_steps)
    print(f"{len(ds)} windows from {len(ds.frames)} episodes")
    loader = DataLoader(ds, batch_size=batch, shuffle=True, drop_last=True)
    cfg = dict(num_slots=num_slots, d_slot=d_slot, use_decoder=True, pred_window=2,
               conditional=True, n_dynamic=2, stride=stride, n_steps=n_steps,
               residual=True, locality_tau=tau, motion_content=motion_content,
               second_order=second_order, direct_velocity=direct_velocity)
    model = EntityJEPA(num_slots=num_slots, d_slot=d_slot, use_decoder=True,
                       pred_window=2, conditional=True, n_dynamic=2, locality_tau=tau,
                       motion_content=motion_content, second_order=second_order,
                       direct_velocity=direct_velocity).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lk = dict(lam_inv=lam_inv, lam_recon=lam_recon, lam_var=25.0, lam_cov=1.0,
              lam_rate=lam_rate, motion_weight=motion_weight, gamma=gamma,
              lam_vground=lam_vground, lam_vel=lam_vel, lam_incr=lam_incr)
    start = 0
    if resume and os.path.exists(save):
        ck = torch.load(save, map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); start = ck.get("step", 0)
        print(f"resumed at step {start}")
    hist, step, t0 = [], start, time.time()
    it = iter(loader)
    while step < steps:
        try:
            bd = next(it)
        except StopIteration:
            it = iter(loader); bd = next(it)
        obs_seq, pos, actions, phi_ball, phi_pad, bvel, bvmask, _b, _p = [x.to(dev) for x in bd]
        parts = phaseb_train_step(model, opt, obs_seq, pos, actions, phi_ball, phi_pad, lk,
                                  bvel=bvel, bvmask=bvmask)
        hist.append(parts)
        if step % log_every == 0:
            print(f"step {step:5d} | loss {parts['loss']:7.2f} | align {parts['align']:.4f} "
                  f"| incr {parts['incr']:.4f} | recon {parts['recon']:.4f} | rate {parts['rate']:.3f} "
                  f"| std ball {parts['std_ball']:.2f} pad {parts['std_pad']:.2f}")
        step += 1
        if step % ckpt_every == 0:
            _save_ckpt(save, model, opt, step, cfg); print(f"  [ckpt @ {step}]")
    _save_ckpt(save, model, opt, step, cfg)
    print(f"\ntrained to step {step} in {time.time()-t0:.0f}s; saved {save}")
    last = hist[-50:]
    print(f"GATE per-slot std: ball {np.mean([h['std_ball'] for h in last]):.3f} "
          f"pad {np.mean([h['std_pad'] for h in last]):.3f} "
          f"min {np.mean([h['std_min'] for h in last]):.3f} (want every slot ~[0.9,1.1]) | "
          f"align {np.mean([h['align'] for h in hist[:50]]):.3f}->{np.mean([h['align'] for h in last]):.3f}")
    return hist


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--records", default="data/records,data/records_rand")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--stride", type=int, default=3)
    p.add_argument("--n-steps", type=int, default=5)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--lam-rate", type=float, default=25.0)
    p.add_argument("--tau", type=float, default=0.15, help="locality (B1 hard ~0.15; larger=softer)")
    p.add_argument("--motion-content", action="store_true", help="3x3 conv1 patch ‖ motion-conv content")
    p.add_argument("--second-order", action="store_true", help="explicit velocity state + integration")
    p.add_argument("--lam-vground", type=float, default=5.0, help="velocity re-grounding weight")
    p.add_argument("--direct-velocity", action="store_true", help="G0: dense velocity head supervised vs blob-track")
    p.add_argument("--lam-vel", type=float, default=25.0, help="direct-velocity loss weight")
    p.add_argument("--lam-incr", type=float, default=0.0, help="whitened-increment matching weight (reading 2)")
    p.add_argument("--save", default="jepa/entity_jepa_phaseB1.pt")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.smoke:
        smoke()
    else:
        train(args.records, steps=args.steps, batch=args.batch, stride=args.stride,
              n_steps=args.n_steps, limit=args.limit, lam_rate=args.lam_rate,
              tau=args.tau, motion_content=args.motion_content, second_order=args.second_order,
              lam_vground=args.lam_vground, direct_velocity=args.direct_velocity,
              lam_vel=args.lam_vel, lam_incr=args.lam_incr, save=args.save, resume=args.resume)
