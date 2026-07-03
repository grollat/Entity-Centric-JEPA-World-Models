"""
Phase A — latent validity. Core fix: stop-grad multi-step latent alignment +
motion-weighted reconstruction + the temporal regularizer (L_rate/L_auto, fed by
blob-track scene-motion-rate), on a >=2-timestep predictor window.

Loss:
  L = λ_inv·align(multi-step, stop-grad encoder future)   # on-manifold + dynamics
    + λ_recon·recon(motion-weighted, frame-diff mask)      # anti-laziness anchor
    + λ_var·var + λ_cov·cov                                # spatial anti-collapse
    + λ_rate·L_rate(‖Δz‖ ~ ball motion φ)                  # temporal anti-laziness (gated)
    + λ_auto·L_auto(increment persistence ≥ ρ_target)      # anti-noise

φ (ball displacement magnitude) and v (velocity vector) come from blob-track
(pixels only). True state is used ONLY as probe/eval, never as model input.

  python -m jepa.phasea --smoke
  python -m jepa.phasea --records "data/records,data/records_rand" --limit 20 --steps 2000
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
from jepa.models import (EntityJEPA, auto_loss, covariance_loss,  # noqa: E402
                         motion_weighted_recon_loss, rate_loss, variance_loss,
                         variance_loss_per_slot, within_slot_std)
from jepa.motion import BlobTrack                       # noqa: E402
from jepa.data import _replay_single_frames, load_records  # noqa: E402
from jepa.train import get_device, _save_ckpt           # noqa: E402


# ---------------------------------------------------------------------------
# Dataset: strided windows of frame-stacks + blob-track phi/v per step.
# ---------------------------------------------------------------------------
class PhaseADataset(Dataset):
    def __init__(self, records, stride=3, n_steps=5, stack=4):
        self.stride = stride
        self.L = n_steps                    # increments / prediction steps
        self.stack = stack
        self.frames, self.cents, self.states, self.actions, self.index = [], [], [], [], []
        bt = BlobTrack()
        for ep, rec in enumerate(records):
            f, s = _replay_single_frames(rec)
            cent = np.stack([bt.centroid(fr) if bt.centroid(fr) is not None
                             else np.array([np.nan, np.nan], np.float32) for fr in f])
            self.frames.append(f)
            self.cents.append(cent)
            self.states.append(s)
            self.actions.append(rec.actions)
            T = f.shape[0] - 1
            for t in range(T - n_steps * stride):
                self.index.append((ep, t))

    def __len__(self):
        return len(self.index)

    def _stack_at(self, ep, end):
        f = self.frames[ep]
        idx = [max(0, end - (self.stack - 1 - k) * self.stride) for k in range(self.stack)]
        return f[idx].astype(np.float32) / 255.0

    def __getitem__(self, i):
        ep, t = self.index[i]
        s = self.stride
        L = self.L
        obs_seq = np.stack([self._stack_at(ep, t + j * s) for j in range(L + 1)])  # (L+1,4,84,84)
        acts = self.actions[ep]
        actions = np.array([acts[min(t + j * s, len(acts) - 1)] for j in range(L)], dtype=np.int64)
        cent = self.cents[ep]
        phi = np.zeros(L, np.float32); vvec = np.zeros((L, 2), np.float32); moving = np.zeros(L, np.float32)
        for j in range(L):
            c0, c1 = cent[t + j * s], cent[t + (j + 1) * s]
            if np.isfinite(c0).all() and np.isfinite(c1).all():
                d = c1 - c0
                phi[j] = float(np.hypot(*d)); vvec[j] = d
                moving[j] = 1.0 if phi[j] > 0.3 else 0.0       # ball actually moved
            else:
                # fallback: frame-diff energy (presence), mark non-moving for L_auto
                fd = np.abs(self.frames[ep][t + (j + 1) * s].astype(np.float32)
                            - self.frames[ep][t + j * s].astype(np.float32)).sum() / 255.0
                phi[j] = fd * 0.0  # keep scale comparable; treat as ~0 ball motion
                moving[j] = 0.0
        st = self.states[ep][t]
        ball = np.array([st["ball"]["x"], st["ball"]["y"], st["ball"]["vx"], st["ball"]["vy"]], np.float32)
        paddle = np.array([st["paddle"]["x"], st["paddle"]["vx"]], np.float32)
        return (torch.from_numpy(obs_seq), torch.from_numpy(actions),
                torch.from_numpy(phi), torch.from_numpy(vvec), torch.from_numpy(moving),
                torch.from_numpy(ball), torch.from_numpy(paddle))


def make_phasea_dataset(records_dir, limit=None, stride=3, n_steps=5):
    return PhaseADataset(load_records(records_dir, limit), stride=stride, n_steps=n_steps)


# ---------------------------------------------------------------------------
# Training step
# ---------------------------------------------------------------------------
def _velocity_autocorr(vvec, moving):
    """rho_target: lag-1 autocorr of the ball velocity VECTOR over moving steps."""
    va = vvec[:, :-1].reshape(-1, 2); vb = vvec[:, 1:].reshape(-1, 2)
    mv = (moving[:, :-1] * moving[:, 1:]).reshape(-1) > 0
    if mv.sum() < 8:
        return 0.9
    a = va[mv].reshape(-1); b = vb[mv].reshape(-1)
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).mean() / (a.std() * b.std() + 1e-6))


def phasea_train_step(model, opt, obs_seq, actions, phi, vvec, moving, lk):
    B, Lp1 = obs_seq.shape[0], obs_seq.shape[1]
    L = Lp1 - 1
    z = [model.bind(obs_seq[:, i]) for i in range(Lp1)]      # encoder latents (grad)
    zf = [zi.reshape(B, -1) for zi in z]                     # (B, K*d)
    d_slot = z[0].shape[-1]

    # --- multi-step rollout align: RESIDUAL prediction (predict Δz; integrate
    #     small deltas -> stays near-manifold) + per-dim TEMPORAL WHITENING so the
    #     tiny dynamic dims carry unit weight and a constant latent (Δẑ=0) pays a
    #     real O(1) cost on them instead of trivially winning. ---
    Zstack = torch.stack(z, dim=1).detach()                  # (B, L+1, K, d)
    dZ = (Zstack[:, 1:] - Zstack[:, :-1]).reshape(-1, *Zstack.shape[2:])  # increments
    sigma = dZ.std(dim=0).clamp_min(lk.get("whiten_floor", 1e-3))  # (K,d) increment scale
    win = [z[0], z[1]]
    align = obs_seq.new_zeros(())
    for i in range(2, Lp1):
        w = torch.stack(win, dim=1)                          # (B,2,K,d)
        if lk.get("residual", True):
            zhat = win[-1] + model.predictor(w, actions[:, i - 1])   # Δz prediction
        else:
            zhat = model.predictor(w, actions[:, i - 1])
        err = ((zhat - z[i].detach()) / sigma) ** 2 if lk.get("whiten", True) \
            else (zhat - z[i].detach()) ** 2
        align = align + err.mean()
        win = [win[1], zhat]
    align = align / max(1, Lp1 - 2)

    # --- recon (grounding) on z_0 ---
    recon_img, _ = model.decoder(z[0])
    recon = motion_weighted_recon_loss(recon_img, obs_seq[:, 0], lk["motion_weight"])

    # --- VICReg on z_0: PER-SLOT variance (pooling is fooled by between-slot
    #     offsets), pooled covariance for decorrelation ---
    z0flat = z[0].reshape(-1, d_slot)
    var = variance_loss_per_slot(z[0], lk["gamma"]); cov = covariance_loss(z0flat)

    # --- L_rate: ||Δz_t|| ~ ball motion φ_t ---
    s_all = torch.cat([(zf[t + 1] - zf[t]).norm(dim=1) for t in range(L)])    # (B*L,)
    phi_all = torch.cat([phi[:, t] for t in range(L)])
    L_rate = rate_loss(s_all, phi_all)

    # --- L_auto: increment persistence >= rho_target (moving steps only) ---
    dz = [zf[t + 1] - zf[t] for t in range(L)]               # L increments
    A = torch.cat(dz[:-1], 0); Bn = torch.cat(dz[1:], 0)      # (B*(L-1), D)
    mv = torch.cat([(moving[:, t] * moving[:, t + 1]) for t in range(L - 1)]) > 0
    if mv.sum() > 8:
        A, Bn = A[mv], Bn[mv]
    rho = _velocity_autocorr(vvec, moving)
    L_auto, a_mean = auto_loss(A, Bn, rho)

    total = (lk["lam_inv"] * align + lk["lam_recon"] * recon + lk["lam_var"] * var
             + lk["lam_cov"] * cov + lk["lam_rate"] * L_rate + lk["lam_auto"] * L_auto)
    opt.zero_grad(); total.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
    opt.step()
    return {"loss": total.item(), "align": align.item(), "recon": recon.item(),
            "var": var.item(), "cov": cov.item(), "rate": L_rate.item(),
            "auto": L_auto.item(), "a_mean": a_mean, "rho": rho,
            "emb_std": within_slot_std(z[0].detach())}   # honest within-slot std


def smoke():
    dev = get_device()
    model = EntityJEPA(num_slots=5, d_slot=32, use_decoder=True, pred_window=2).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    B, L = 4, 5
    obs_seq = torch.rand(B, L + 1, 4, 84, 84, device=dev)
    actions = torch.randint(0, 4, (B, L), device=dev)
    phi = torch.rand(B, L, device=dev)
    vvec = torch.randn(B, L, 2, device=dev)
    moving = (torch.rand(B, L, device=dev) > 0.3).float()
    lk = dict(lam_inv=25, lam_recon=50, lam_var=25, lam_cov=1, lam_rate=25,
              lam_auto=10, motion_weight=500, gamma=1.0)
    parts = phasea_train_step(model, opt, obs_seq, actions, phi, vvec, moving, lk)
    # windowed predictor shape check
    w = torch.stack([model.bind(obs_seq[:, 0]), model.bind(obs_seq[:, 1])], 1)
    assert model.predictor(w, actions[:, 0]).shape == (B, 5, 32)
    print(f"phaseA smoke OK on {dev}:", {k: round(v, 4) for k, v in parts.items()})


def train(records_dir, steps=2000, batch=48, lr=3e-4, num_slots=5, d_slot=32,
          stride=3, n_steps=5, limit=None, lam_inv=25.0, lam_recon=50.0,
          lam_rate=25.0, lam_auto=10.0, motion_weight=500.0, gamma=1.0,
          log_every=100, ckpt_every=500, save="jepa/entity_jepa_phaseA.pt", resume=False):
    dev = get_device()
    print(f"device={dev}; building Phase-A dataset (stride={stride}, n_steps={n_steps}) ...")
    ds = make_phasea_dataset(records_dir, limit=limit, stride=stride, n_steps=n_steps)
    print(f"{len(ds)} windows from {len(ds.frames)} episodes")
    loader = DataLoader(ds, batch_size=batch, shuffle=True, drop_last=True)
    cfg = dict(num_slots=num_slots, d_slot=d_slot, use_decoder=True,
               pred_window=2, stride=stride, n_steps=n_steps, residual=True)
    model = EntityJEPA(num_slots=num_slots, d_slot=d_slot, use_decoder=True, pred_window=2).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lk = dict(lam_inv=lam_inv, lam_recon=lam_recon, lam_var=25.0, lam_cov=1.0,
              lam_rate=lam_rate, lam_auto=lam_auto, motion_weight=motion_weight,
              gamma=gamma, residual=True, whiten=True)

    start = 0
    if resume and os.path.exists(save):
        ck = torch.load(save, map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); start = ck.get("step", 0)
        print(f"resumed at step {start}")

    hist, step, t0 = [], start, time.time()
    it = iter(loader)
    while step < steps:
        try:
            batch_data = next(it)
        except StopIteration:
            it = iter(loader); batch_data = next(it)
        obs_seq, actions, phi, vvec, moving, _, _ = [x.to(dev) for x in batch_data]
        parts = phasea_train_step(model, opt, obs_seq, actions, phi, vvec, moving, lk)
        hist.append(parts)
        if step % log_every == 0:
            print(f"step {step:5d} | loss {parts['loss']:7.2f} | align {parts['align']:.4f} "
                  f"| recon {parts['recon']:.4f} | rate {parts['rate']:.3f} | auto {parts['auto']:.3f} "
                  f"| a~{parts['a_mean']:.2f}/ρ{parts['rho']:.2f} | cov {parts['cov']:.2f} "
                  f"| emb_std {parts['emb_std']:.3f}")
        step += 1
        if step % ckpt_every == 0:
            _save_ckpt(save, model, opt, step, cfg); print(f"  [ckpt @ {step}]")
    _save_ckpt(save, model, opt, step, cfg)
    dt = time.time() - t0
    print(f"\ntrained to step {step} in {dt:.0f}s ({(step-start)/max(dt,1):.2f} it/s); saved {save}")
    last = hist[-50:]
    print(f"GATE emb_std~{np.mean([h['emb_std'] for h in last]):.3f} | "
          f"align {np.mean([h['align'] for h in hist[:50]]):.4f}->{np.mean([h['align'] for h in last]):.4f} | "
          f"rate {np.mean([h['rate'] for h in last]):.3f} | a_mean~{np.mean([h['a_mean'] for h in last]):.2f}")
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
    p.add_argument("--lam-inv", type=float, default=25.0)
    p.add_argument("--lam-rate", type=float, default=25.0)
    p.add_argument("--lam-auto", type=float, default=10.0)
    p.add_argument("--save", default="jepa/entity_jepa_phaseA.pt")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.smoke:
        smoke()
    else:
        train(args.records, steps=args.steps, batch=args.batch, stride=args.stride,
              n_steps=args.n_steps, limit=args.limit, lam_inv=args.lam_inv,
              lam_rate=args.lam_rate, lam_auto=args.lam_auto, save=args.save, resume=args.resume)
