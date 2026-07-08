"""
Watch loop — Phase 1 of the Entity-JEPA spec: train the full pipeline
(CNN -> binder -> slots -> relational predictor) with VICReg and *read the
collapse metric first*.

Gate (spec Phase 1): `emb_std` stabilizes near gamma (~0.5-1.5), does not crash
to 0; `align` (inv) decreasing.

  python -m jepa.train --smoke                 # no data, validates the core
  python -m jepa.train --records data/records --steps 3000
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.models import (EntityJEPA, covariance_loss, jepa_loss,  # noqa: E402
                         motion_weighted_recon_loss, variance_loss)


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train_step(model, opt, obs, action, next_obs, loss_kwargs):
    online = model.bind(obs)                       # z_t  (B,K,d)
    pred = model.predictor(online, action)         # predicted next slots
    with torch.no_grad():
        target = model.bind(next_obs)              # stop-grad target (z_{t+1})
    loss, parts = jepa_loss(pred, target, online, **loss_kwargs)
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
    opt.step()
    return parts


def recon_train_step(model, opt, obs_seq, actions, lk):
    """k-step prediction + motion-weighted full-stack reconstruction + VICReg.

    obs_seq: (B, H+1, C, 84, 84); actions: (B, H).
    """
    B, Hp1 = obs_seq.shape[0], obs_seq.shape[1]
    H = actions.shape[1]
    z0 = model.bind(obs_seq[:, 0])                  # online slots (B,K,d)

    # --- latent self-target k-step prediction (OFF by default now) ---
    # NOTE: a time-constant latent satisfies this trivially (constant predicts
    # constant over any horizon) while VICReg only blocks spatial collapse, so
    # this term *rewards* temporal laziness. lam_inv defaults to 0; the dynamics
    # pressure is instead grounded in pixels via decoded prediction below.
    align = obs_seq.new_zeros(())
    if H > 0 and lk["lam_inv"] > 0:
        pred = z0
        for i in range(H):
            pred = model.predictor(pred, actions[:, i])
            with torch.no_grad():
                target = model.bind(obs_seq[:, i + 1])
            align = align + F.mse_loss(pred, target.detach())
        align = align / H

    # --- GROUNDED prediction: decode predicted slots, match REAL future pixels.
    # A constant latent decodes to the current frame, which mismatches the moved
    # ball -> this pressure cannot be satisfied by going static. (lam_pred>0) ---
    pred_recon = obs_seq.new_zeros(())
    if H > 0 and lk.get("lam_pred", 0) > 0:
        pred = z0
        for i in range(H):
            pred = model.predictor(pred, actions[:, i])
        rec_f, _ = model.decoder(pred)
        pred_recon = motion_weighted_recon_loss(rec_f, obs_seq[:, H], lk["motion_weight"])

    # --- reconstruction (the "retain the ball" lever) ---
    recon, masks = model.decoder(z0)
    rec = motion_weighted_recon_loss(recon, obs_seq[:, 0], lk["motion_weight"])

    # --- VICReg anti-collapse on the online slots ---
    z = z0.reshape(-1, z0.shape[-1])
    var = variance_loss(z, lk["gamma"])
    cov = covariance_loss(z)

    total = (lk["lam_inv"] * align + lk["lam_var"] * var + lk["lam_cov"] * cov
             + lk["lam_recon"] * rec + lk.get("lam_pred", 0.0) * pred_recon)
    opt.zero_grad()
    total.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
    opt.step()
    _f = lambda x: x.item() if torch.is_tensor(x) else float(x)
    return {"loss": total.item(), "align": _f(align.detach() if torch.is_tensor(align) else align),
            "recon": rec.item(),
            "pred": _f(pred_recon.detach() if torch.is_tensor(pred_recon) else pred_recon),
            "var": var.item(), "cov": cov.item(),
            "emb_std": z.detach().std(dim=0).mean().item()}


def _save_ckpt(path, model, opt, step, cfg, atomic=True):
    """Save a resumable checkpoint (model + optimizer + step). Atomic via rename
    so a crash mid-write can't corrupt the file."""
    blob = {"model": model.state_dict(), "opt": opt.state_dict(),
            "step": step, "config": cfg}
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if atomic:
        tmp = path + ".tmp"
        torch.save(blob, tmp)
        os.replace(tmp, path)
    else:
        torch.save(blob, path)


def train_recon(records_dir, steps=4000, batch=64, lr=3e-4, num_slots=5, d_slot=32,
                horizon=0, stride=4, lam_recon=50.0, lam_inv=0.0, lam_pred=0.0,
                motion_weight=500.0, limit=None, gamma=1.0, log_every=100,
                ckpt_every=500, save="jepa/entity_jepa_recon.pt", resume=False):
    from jepa.data import make_seq_dataset
    dev = get_device()
    print(f"device={dev}; building seq dataset (H={horizon}, stride={stride}) "
          f"from {records_dir} ...")
    ds = make_seq_dataset(records_dir, limit=limit, horizon=horizon, stride=stride)
    print(f"{len(ds)} windows from {len(ds.frames)} episodes")
    loader = DataLoader(ds, batch_size=batch, shuffle=True, drop_last=True)

    cfg = dict(num_slots=num_slots, d_slot=d_slot, use_decoder=True,
               horizon=horizon, stride=stride)
    model = EntityJEPA(num_slots=num_slots, d_slot=d_slot, use_decoder=True).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lk = dict(lam_inv=lam_inv, lam_var=25.0, lam_cov=1.0, lam_recon=lam_recon,
              lam_pred=lam_pred, motion_weight=motion_weight, gamma=gamma)

    start = 0
    if resume and os.path.exists(save):
        ck = torch.load(save, map_location=dev)
        model.load_state_dict(ck["model"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        start = ck.get("step", 0)
        print(f"resumed from {save} at step {start}")

    hist, step, t0 = [], start, time.time()
    it = iter(loader)
    while step < steps:
        try:
            obs_seq, actions, _, _ = next(it)
        except StopIteration:
            it = iter(loader)
            obs_seq, actions, _, _ = next(it)
        parts = recon_train_step(model, opt, obs_seq.to(dev), actions.to(dev), lk)
        hist.append(parts)
        if step % log_every == 0:
            print(f"step {step:5d} | loss {parts['loss']:8.3f} | recon {parts['recon']:.4f} "
                  f"| pred {parts['pred']:.4f} | align {parts['align']:.4f} "
                  f"| var {parts['var']:.4f} | cov {parts['cov']:.3f} "
                  f"| emb_std {parts['emb_std']:.4f}")
        step += 1
        if step % ckpt_every == 0:
            _save_ckpt(save, model, opt, step, cfg)
            print(f"  [checkpoint @ step {step} -> {save}]")
    dt = time.time() - t0
    _save_ckpt(save, model, opt, step, cfg)
    print(f"\ntrained to step {step} ({step-start} this run) in {dt:.1f}s "
          f"({(step-start)/max(dt,1e-9):.1f} it/s); saved {save}")
    if not hist:
        return hist
    last = hist[-50:]
    print(f"GATE emb_std~{np.mean([h['emb_std'] for h in last]):.3f} | "
          f"align {np.mean([h['align'] for h in hist[:50]]):.4f}->{np.mean([h['align'] for h in last]):.4f} | "
          f"recon {np.mean([h['recon'] for h in hist[:50]]):.4f}->{np.mean([h['recon'] for h in last]):.4f}")
    return hist


def smoke():
    """Validate the entity model core on random tensors (no gym/data)."""
    dev = get_device()
    model = EntityJEPA(num_slots=5, d_slot=32).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    obs = torch.rand(8, 4, 84, 84, device=dev)
    nxt = torch.rand(8, 4, 84, 84, device=dev)
    act = torch.randint(0, 4, (8,), device=dev)
    parts = train_step(model, opt, obs, act, nxt,
                       dict(lam_inv=25, lam_var=25, lam_cov=1, gamma=1.0))
    slots, pred = model(obs, act)
    assert slots.shape == (8, 5, 32), slots.shape
    assert pred.shape == (8, 5, 32), pred.shape
    # attention shapes
    _, attn = model.bind(obs, return_attn=True)
    assert attn.shape == (8, 5, 49), attn.shape
    print(f"smoke OK on {dev}:", {k: round(v, 4) for k, v in parts.items()})

    # decoder + k-step recon path
    dmodel = EntityJEPA(num_slots=5, d_slot=32, use_decoder=True).to(dev)
    dopt = torch.optim.Adam(dmodel.parameters(), lr=3e-4)
    H = 4
    obs_seq = torch.rand(4, H + 1, 4, 84, 84, device=dev)
    acts = torch.randint(0, 4, (4, H), device=dev)
    from jepa.models import motion_weighted_recon_loss
    rec, masks = dmodel.decoder(dmodel.bind(obs_seq[:, 0]))
    assert rec.shape == (4, 4, 84, 84), rec.shape
    assert masks.shape == (4, 5, 1, 84, 84), masks.shape
    lk = dict(lam_inv=25.0, lam_var=25.0, lam_cov=1.0, lam_recon=50.0,
              motion_weight=20.0, gamma=1.0)
    dparts = recon_train_step(dmodel, dopt, obs_seq, acts, lk)
    print(f"recon smoke OK on {dev}:", {k: round(v, 4) for k, v in dparts.items()})


def train(records_dir, steps=3000, batch=128, lr=3e-4, num_slots=5, d_slot=32,
          limit=None, gamma=1.0, log_every=100, save="jepa/entity_jepa.pt"):
    from jepa.data import make_dataset
    dev = get_device()
    print(f"device={dev}; building dataset from {records_dir} ...")
    ds = make_dataset(records_dir, limit=limit)
    print(f"{len(ds)} transitions from {len(ds.frames)} episodes")
    loader = DataLoader(ds, batch_size=batch, shuffle=True, drop_last=True,
                        num_workers=0)

    model = EntityJEPA(num_slots=num_slots, d_slot=d_slot).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_kwargs = dict(lam_inv=25, lam_var=25, lam_cov=1, gamma=gamma)

    history = []
    step = 0
    t0 = time.time()
    data_iter = iter(loader)
    while step < steps:
        try:
            obs, action, next_obs, _, _ = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            obs, action, next_obs, _, _ = next(data_iter)
        parts = train_step(model, opt,
                           obs.to(dev), action.to(dev), next_obs.to(dev),
                           loss_kwargs)
        history.append(parts)
        if step % log_every == 0:
            print(f"step {step:5d} | loss {parts['loss']:8.3f} | "
                  f"inv {parts['inv']:.4f} | var {parts['var']:.4f} | "
                  f"cov {parts['cov']:.4f} | emb_std {parts['emb_std']:.4f}")
        step += 1
    dt = time.time() - t0
    os.makedirs(os.path.dirname(save) or ".", exist_ok=True)
    torch.save({"model": model.state_dict(),
                "config": dict(num_slots=num_slots, d_slot=d_slot)}, save)
    print(f"\ntrained {steps} steps in {dt:.1f}s ({steps/dt:.1f} it/s); saved {save}")

    # Phase-1 gate summary
    last = history[-50:]
    emb = np.mean([h["emb_std"] for h in last])
    inv0 = np.mean([h["inv"] for h in history[:50]])
    inv1 = np.mean([h["inv"] for h in last])
    print(f"GATE  emb_std(final~50) = {emb:.3f}  (want ~{gamma*0.5:.1f}-{gamma*1.5:.1f}, not ->0)")
    print(f"GATE  align inv: {inv0:.4f} -> {inv1:.4f}  ({'decreasing' if inv1 < inv0 else 'NOT decreasing'})")
    return history


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--records", default="data/records")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--slots", type=int, default=5)
    p.add_argument("--dslot", type=int, default=32)
    p.add_argument("--limit", type=int, default=None, help="max episodes per dir")
    p.add_argument("--save", default="jepa/entity_jepa.pt", help="checkpoint path")
    p.add_argument("--recon", action="store_true",
                   help="k-step + motion-weighted reconstruction training")
    p.add_argument("--horizon", type=int, default=0,
                   help="0 = recon-only (isolate the encoding fix); >0 adds grounded prediction")
    p.add_argument("--stride", type=int, default=4, help="frame spacing in the stack")
    p.add_argument("--lam-recon", type=float, default=50.0)
    p.add_argument("--lam-inv", type=float, default=0.0,
                   help="latent self-target k-step weight (degenerate; default off)")
    p.add_argument("--lam-pred", type=float, default=0.0,
                   help="grounded decoded-prediction weight (needs horizon>0)")
    p.add_argument("--motion-weight", type=float, default=500.0)
    p.add_argument("--ckpt-every", type=int, default=500)
    p.add_argument("--resume", action="store_true",
                   help="resume from --save checkpoint if it exists")
    args = p.parse_args()
    if args.smoke:
        smoke()
    elif args.recon:
        train_recon(args.records, steps=args.steps, batch=args.batch,
                    num_slots=args.slots, d_slot=args.dslot, limit=args.limit,
                    horizon=args.horizon, stride=args.stride, lam_recon=args.lam_recon,
                    lam_inv=args.lam_inv, lam_pred=args.lam_pred,
                    motion_weight=args.motion_weight, save=args.save,
                    ckpt_every=args.ckpt_every, resume=args.resume)
    else:
        train(args.records, steps=args.steps, batch=args.batch,
              num_slots=args.slots, d_slot=args.dslot, limit=args.limit,
              save=args.save)
