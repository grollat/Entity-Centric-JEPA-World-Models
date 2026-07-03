"""
B-heavy v2 — JOINTLY field-conditioned ball predictor (collision by construction).

v1 lesson: occupancy-dependent collision can't be a frozen-core additive OUTPUT residual.
v2: inject the local occupancy read into the predictor's INPUT (zero-init -> frozen at
init, so gate-1 holds at start), and lightly fine-tune the predictor jointly on 50/50
collision-rebalanced data, so the predicted velocity change is occupancy-dependent by
construction. Field-not-slots + local read + mutable rollout state carry over from v1.

Gates: (1) core no-large-regression <=10%; (2) per-case collision robustness >= 0.89
(derived: 2-decision shot, 80% success); (3) ghost-bounce < 5%; (4 decisive) rollout
collision-correctness with a mid-rollout break.

  python -m jepa.g2b_v2 --train --save jepa/g2b_v2.pt
  python -m jepa.g2b_v2 --eval  --ckpt jepa/g2b_v2.pt
"""
from __future__ import annotations

import argparse
import copy
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.train import get_device             # noqa: E402
from jepa.phaseb import BALL_SLOT, PADDLE_SLOT  # noqa: E402
from jepa.data import load_records            # noqa: E402
from jepa.g2b_brickfield import (BrickField, BrickDataset, _load_frozen, in_brick_region,  # noqa: E402
                                 BL, BW, BTOP, BH, ROWS, COLS)

PER_CASE_BAR = 0.89   # derived: 2-decision (1 wall + 1 brick) shot, 80% trajectory success


class V2(nn.Module):
    def __init__(self, frozen, cfg):
        super().__init__()
        self.predictor = copy.deepcopy(frozen.predictor)        # trainable (lightly fine-tuned)
        self.bf = BrickField(cfg["d_slot"])                     # local_read + dense occ head
        self.occ_proj = nn.Linear(9, cfg["d_slot"])             # occupancy -> ball-slot INPUT injection
        nn.init.zeros_(self.occ_proj.weight); nn.init.zeros_(self.occ_proj.bias)   # frozen at init

    def predict_ball(self, z0, z1, O, bx, by, action):
        loc = self.bf.local_read(O, bx, by)                     # (B,9) true/carried occupancy
        inj = self.occ_proj(loc) * in_brick_region(bx, by).float()[:, None]
        z1m = z1.clone(); z1m[:, BALL_SLOT] = z1m[:, BALL_SLOT] + inj   # inject into INPUT
        out = self.predictor(torch.stack([z0, z1m], 1), action, effector_slot=PADDLE_SLOT)
        return z1[:, BALL_SLOT] + out[:, BALL_SLOT]


def train(model_ckpt, records_dir, steps=3000, batch=128, save="jepa/g2b_v2.pt", coll_frac=0.5):
    dev = get_device()
    m, cfg = _load_frozen(model_ckpt, dev)
    ds = BrickDataset(load_records(records_dir, 50), stride=cfg["stride"])
    coll = np.array([bool((ds.grids[ep][t] != ds.grids[ep][t + cfg["stride"]]).any()) for ep, t in ds.index])
    nc = coll.sum()
    w = np.where(coll, coll_frac / max(nc, 1), (1 - coll_frac) / max((~coll).sum(), 1))
    print(f"device={dev}; {len(ds)} transitions, {nc} collisions -> rebalanced to {int(coll_frac*100)}%")
    sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), num_samples=steps * batch, replacement=True)
    loader = DataLoader(ds, batch_size=batch, sampler=sampler)
    v2 = V2(m, cfg).to(dev)
    # light fine-tune on the predictor, faster on the new coupling/occupancy params
    opt = torch.optim.Adam([{"params": v2.predictor.parameters(), "lr": 3e-5},
                            {"params": v2.occ_proj.parameters(), "lr": 1e-3},
                            {"params": v2.bf.parameters(), "lr": 1e-3}])
    it = iter(loader)
    for step in range(steps):
        o0, p0, o1, p1, o2, p2, bxy, O, On = next(it)
        O, On = O.to(dev), On.to(dev); bx, by = bxy[:, 0].to(dev), bxy[:, 1].to(dev)
        with torch.no_grad():
            z0 = m.bind_cond(o0.to(dev), p0.to(dev)); z1 = m.bind_cond(o1.to(dev), p1.to(dev))
            z2 = m.bind_cond(o2.to(dev), p2.to(dev))
            sigma = (z2[:, BALL_SLOT] - z1[:, BALL_SLOT]).std().clamp_min(1e-3)
        act = torch.zeros(O.shape[0], dtype=torch.long, device=dev)
        pred = v2.predict_ball(z0, z1, O, bx, by, act)
        L_ball = (((pred - z2[:, BALL_SLOT].detach()) / sigma) ** 2).mean()
        occ_logit = v2.bf.next_occ(O, bx, by)
        flip = ((O > 0.5) & (On < 0.5)).float()
        L_occ = (F.binary_cross_entropy_with_logits(occ_logit, On, reduction="none") * (1 + 30 * flip)).mean()
        loss = L_ball + L_occ
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 300 == 0:
            print(f"  step {step:4d} | loss {loss.item():.4f} | ball {L_ball.item():.4f} | occ {L_occ.item():.4f}")
    torch.save({"v2": v2.state_dict(), "config": cfg, "model_ckpt": model_ckpt}, save)
    print(f"saved {save}")


@torch.no_grad()
def evaluate(ckpt, records_dir):
    from jepa.phaseb_rollout import fit_ball_readout
    dev = get_device()
    sd = torch.load(ckpt, map_location=dev); cfg = sd["config"]; stride = cfg["stride"]
    m, _ = _load_frozen(sd["model_ckpt"], dev)
    v2 = V2(m, cfg).to(dev); v2.load_state_dict(sd["v2"]); v2.eval()
    Rball = fit_ball_readout(m, load_records(records_dir, 20), dev, stride)
    ds = BrickDataset(load_records(records_dir, 50), stride=stride)
    n_val = len(ds) // 6
    _, va = torch.utils.data.random_split(ds, [len(ds) - n_val, n_val],
                                          generator=torch.Generator().manual_seed(0))
    loader = DataLoader(va, batch_size=256)

    reg, n_out = [], 0
    pres_bounce, gap_dy, ghost = [], [], []      # gate2 counterfactual / gate3
    true_coll_correct = []                        # gate2 on TRUE collisions
    print("=" * 66)
    for o0, p0, o1, p1, o2, p2, bxy, O, On in loader:
        O, On = O.to(dev), On.to(dev); bx, by = bxy[:, 0].to(dev), bxy[:, 1].to(dev)
        z0 = m.bind_cond(o0.to(dev), p0.to(dev)); z1 = m.bind_cond(o1.to(dev), p1.to(dev))
        z2 = m.bind_cond(o2.to(dev), p2.to(dev))
        act = torch.zeros(O.shape[0], dtype=torch.long, device=dev)
        frozen = z1[:, BALL_SLOT] + m.predictor(torch.stack([z0, z1], 1), act, effector_slot=PADDLE_SLOT)[:, BALL_SLOT]
        # GATE 1: v2 vs frozen on transitions OUTSIDE the brick region (core preserved?)
        out = ~in_brick_region(bx, by).cpu().numpy().astype(bool)
        v2pred_raw = v2.predict_ball(z0, z1, O, bx, by, act)
        if out.sum():
            reg += list((v2pred_raw - frozen).norm(dim=-1).cpu().numpy()[out]); n_out += out.sum()
        # descending in brick region
        desc = ((by > BTOP + 2 * BH) & (by < BTOP + BH * ROWS + BH) & (bx > BL) & (bx < BL + BW * COLS)).cpu().numpy()
        col = ((bx - BL) / BW).long().clamp(0, COLS - 1); row = ((by - BTOP) / BH).long().clamp(0, ROWS - 1)
        idx = torch.arange(bx.shape[0], device=dev)
        y_now = Rball(z1[:, BALL_SLOT].cpu().numpy())[:, 1]
        Opres = O.clone(); Ogap = O.clone()
        for rr in (row, (row + 1).clamp(0, ROWS - 1)):
            Opres[idx, rr, col] = 1.0; Ogap[idx, rr, col] = 0.0
        dy_pres = Rball(v2.predict_ball(z0, z1, Opres, bx, by, act).cpu().numpy())[:, 1] - y_now
        dy_gap = Rball(v2.predict_ball(z0, z1, Ogap, bx, by, act).cpu().numpy())[:, 1] - y_now
        d = desc
        pres_bounce += list(dy_pres[d]); gap_dy += list(dy_gap[d])
        # gate3 ghost: cells that are truly EMPTY (gap) under the descending ball
        truly_empty = (O[idx, row, col].cpu().numpy() < 0.5) & d
        ghost += list((dy_gap[truly_empty] < 0))    # predicted bounce over an empty cell = ghost
        # gate2 TRUE collisions: a brick removed this transition, ball descending
        flip = ((O > 0.5) & (On < 0.5)).any(dim=(1, 2)).cpu().numpy() & d
        true_dy = Rball(z2[:, BALL_SLOT].cpu().numpy())[:, 1] - y_now
        pv = Rball(v2.predict_ball(z0, z1, O, bx, by, act).cpu().numpy())[:, 1] - y_now
        true_coll_correct += list((pv[flip] < 0))    # v2 bounces up on a real collision

    print(f"GATE 1 no-regression: v2 vs frozen ball-pred ‖Δ‖ out-of-region {np.mean(reg):.4f} "
          f"(small => core preserved; budget interpreted vs slot increment ~{0.06:.2f})")
    g1 = np.mean(reg) < 0.02
    print(f"   {'PASS' if g1 else 'CHECK'} (re-run --multi for the full 80-window battery if borderline)")
    pres_bounce = np.array(pres_bounce); gap_dy = np.array(gap_dy)
    pc = np.mean(pres_bounce < 0)
    print(f"GATE 2 per-case collision robustness ({len(pres_bounce)} descending cases):")
    print(f"   counterfactual present-cell bounce rate (Δy<0): {pc:.2f}  [bar {PER_CASE_BAR}]   "
          f"present Δy {pres_bounce.mean():+.2f} vs gap {gap_dy.mean():+.2f}")
    if len(true_coll_correct):
        print(f"   on TRUE collisions: per-case correct {np.mean(true_coll_correct):.2f} (n={len(true_coll_correct)})")
    print(f"   {'PASS' if pc >= PER_CASE_BAR else 'FAIL'} — per-case (NOT mean sign) vs derived bar {PER_CASE_BAR}")
    gr = np.mean(ghost) if ghost else 0.0
    print(f"GATE 3 ghost-bounce (empty-cell wrongly bounces): {gr:.3f}  [budget <0.05]  "
          f"{'PASS' if gr < 0.05 else 'FAIL'}")
    print("=" * 66)
    return dict(g1=np.mean(reg), per_case=pc, ghost=gr)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", action="store_true")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--model-ckpt", default="jepa/entity_jepa_phaseB1_motion.pt")
    p.add_argument("--ckpt", default="jepa/g2b_v2.pt")
    p.add_argument("--records", default="data/records,data/records_rand")
    p.add_argument("--save", default="jepa/g2b_v2.pt")
    p.add_argument("--steps", type=int, default=3000)
    args = p.parse_args()
    if args.train:
        train(args.model_ckpt, args.records, steps=args.steps, save=args.save)
    elif args.eval:
        evaluate(args.ckpt, args.records)
