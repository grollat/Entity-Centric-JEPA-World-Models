"""
G2b — a mutable brick OCCUPANCY FIELD, queried locally by the ball.

The first many-and-spatial entity class (~48 bricks) — represented NOT as 48 slots but
as a spatial occupancy field, queried locally at the ball position (the same
position-indexed local read that solved binding), carried as MUTABLE rollout state.

Locked decisions (per spec):
  1. FIELD, not per-brick slots.
  2. MUTABLE rollout state: when the predicted ball hits a brick, the rollout flips that
     cell empty, so the next step's query sees the gap and does not bounce off it again.
  3. Brick pathway ADDED on top of the FROZEN ball/paddle/bounce core (zero-init -> no
     regression at init). Supervise the DENSE next-occupancy grid (not the sparse change).

  python -m jepa.g2b_brickfield --train --save jepa/g2b_brickfield.pt
  python -m jepa.g2b_brickfield --eval  --ckpt jepa/g2b_brickfield.pt
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.models import EntityJEPA            # noqa: E402
from jepa.train import get_device             # noqa: E402
from jepa.phaseb import BALL_SLOT, PADDLE_SLOT  # noqa: E402
from jepa.data import load_records            # noqa: E402
from jepa.g2_events import _replay_with_bricks  # noqa: E402

W, H = 200.0, 240.0
STACK = 4
# brick region geometry (from core): x[8,192] cols=8 w=23 ; y[40,100] rows=6 h=10
BL, BW, BTOP, BH, ROWS, COLS = 8.0, 23.0, 40.0, 10.0, 6, 8


def _norm(x, y):
    return np.array([x / W * 2 - 1, y / H * 2 - 1], np.float32)


def ball_to_grid_norm(bx, by):
    """ball sim-coords -> grid normalized [-1,1] coords for grid_sample (col=x, row=y)."""
    gx = (bx - BL) / (BW * COLS) * 2 - 1
    gy = (by - BTOP) / (BH * ROWS) * 2 - 1
    return gx, gy


class BrickField(nn.Module):
    def __init__(self, d_slot, rows=ROWS, cols=COLS):
        super().__init__()
        self.rows, self.cols = rows, cols
        # 3x3 local-read offsets in grid-cell units (RF ~1 cell < brick spacing)
        off = torch.tensor([(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)], dtype=torch.float32)
        self.register_buffer("offsets", off)               # (9,2) in cell units
        # brick-dependent bounce correction (zero-init -> frozen core at init)
        self.bounce = nn.Sequential(nn.Linear(d_slot + 9, 64), nn.ReLU(), nn.Linear(64, d_slot))
        nn.init.zeros_(self.bounce[-1].weight); nn.init.zeros_(self.bounce[-1].bias)
        # dense occupancy head: [O, ball-cell heatmap] (2,R,C) -> next-O logits (1,R,C)
        self.occ = nn.Sequential(nn.Conv2d(2, 16, 3, padding=1), nn.ReLU(),
                                 nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
                                 nn.Conv2d(16, 1, 3, padding=1))

    def local_read(self, O, bx, by):
        """bilinear-sample O over a 3x3 cell neighborhood at the ball position. (B,9)"""
        B = O.shape[0]
        gx, gy = ball_to_grid_norm(bx, by)                 # (B,)
        base = torch.stack([gx, gy], -1)[:, None, :]       # (B,1,2)
        offn = self.offsets[None] * torch.tensor([2.0 / self.cols, 2.0 / self.rows], device=O.device)
        grid = base + offn[None][0]                         # (B,9,2)
        samp = F.grid_sample(O[:, None], grid[:, None], align_corners=False, padding_mode="zeros")
        return samp.reshape(B, 9)

    def ball_heatmap(self, O, bx, by):
        """soft one-hot of the ball's grid cell (B,R,C)."""
        B = O.shape[0]
        col = (bx - BL) / BW; row = (by - BTOP) / BH       # cell coords (B,)
        rr = torch.arange(self.rows, device=O.device).view(1, -1, 1)
        cc = torch.arange(self.cols, device=O.device).view(1, 1, -1)
        hm = torch.exp(-(((rr - row[:, None, None]) ** 2) + ((cc - col[:, None, None]) ** 2)) / 0.5)
        return hm

    def next_occ(self, O, bx, by):
        hm = self.ball_heatmap(O, bx, by)
        x = torch.stack([O, hm], 1)                        # (B,2,R,C)
        return self.occ(x).squeeze(1)                      # logits (B,R,C)

    def bounce_correction(self, ball_slot, O, bx, by):
        loc = self.local_read(O, bx, by)
        return self.bounce(torch.cat([ball_slot, loc], -1))


class BrickDataset(Dataset):
    def __init__(self, records, stride=3):
        self.stride = stride
        self.frames, self.pos, self.ball_xy, self.states, self.grids, self.index = [], [], [], [], [], []
        for ep, rec in enumerate(records):
            f, s, g = _replay_with_bricks(rec)
            py = rec.config.get("paddle_y", 220.0)
            pos = np.stack([np.stack([_norm(st["ball"]["x"], st["ball"]["y"]),
                                      _norm(st["paddle"]["x"], py)]) for st in s])
            bxy = np.array([[st["ball"]["x"], st["ball"]["y"]] for st in s], np.float32)
            self.frames.append(f); self.pos.append(pos); self.ball_xy.append(bxy)
            self.states.append(s); self.grids.append(g.reshape(g.shape[0], ROWS, COLS))
            T = f.shape[0] - 1
            for t in range(STACK * stride, T - stride):
                self.index.append((ep, t))

    def __len__(self):
        return len(self.index)

    def _stack(self, ep, end):
        s = self.stride
        idx = [max(0, end - (STACK - 1 - k) * s) for k in range(STACK)]
        return self.frames[ep][idx].astype(np.float32) / 255.0

    def __getitem__(self, i):
        ep, t = self.index[i]; s = self.stride
        o0, o1, o2 = self._stack(ep, t - s), self._stack(ep, t), self._stack(ep, t + s)
        return (torch.from_numpy(o0), torch.from_numpy(self.pos[ep][t - s]),
                torch.from_numpy(o1), torch.from_numpy(self.pos[ep][t]),
                torch.from_numpy(o2), torch.from_numpy(self.pos[ep][t + s]),
                torch.from_numpy(self.ball_xy[ep][t]),
                torch.from_numpy(self.grids[ep][t]), torch.from_numpy(self.grids[ep][t + s]))


def _load_frozen(ckpt, dev):
    sd = torch.load(ckpt, map_location=dev); cfg = sd["config"]
    m = EntityJEPA(num_slots=cfg["num_slots"], d_slot=cfg["d_slot"], use_decoder=True,
                   pred_window=cfg["pred_window"], conditional=True, n_dynamic=cfg.get("n_dynamic", 2),
                   locality_tau=cfg.get("locality_tau", 0.15),
                   motion_content=cfg.get("motion_content", False)).to(dev)
    m.load_state_dict(sd["model"], strict=False); m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, cfg


def in_brick_region(bx, by):
    # include one brick-row margin ABOVE (descending-approach zone to row 0) and BELOW,
    # so the injection covers the approach ticks; still localized to the brick field (gate 1).
    return (bx >= BL) & (bx <= BL + BW * COLS) & (by >= BTOP - BH) & (by <= BTOP + BH * ROWS + BH)


def train(model_ckpt, records_dir, steps=2000, batch=128, save="jepa/g2b_brickfield.pt"):
    dev = get_device()
    m, cfg = _load_frozen(model_ckpt, dev)
    ds = BrickDataset(load_records(records_dir, 50), stride=cfg["stride"])
    print(f"device={dev}; {len(ds)} transitions")
    bf = BrickField(cfg["d_slot"]).to(dev)
    opt = torch.optim.Adam(bf.parameters(), lr=3e-4)
    loader = DataLoader(ds, batch_size=batch, shuffle=True); it = iter(loader)
    for step in range(steps):
        try:
            o0, p0, o1, p1, o2, p2, bxy, O, On = next(it)
        except StopIteration:
            it = iter(loader); o0, p0, o1, p1, o2, p2, bxy, O, On = next(it)
        O, On = O.to(dev), On.to(dev); bx, by = bxy[:, 0].to(dev), bxy[:, 1].to(dev)
        with torch.no_grad():
            z0 = m.bind_cond(o0.to(dev), p0.to(dev)); z1 = m.bind_cond(o1.to(dev), p1.to(dev))
            z2 = m.bind_cond(o2.to(dev), p2.to(dev))
            frozen = z1[:, BALL_SLOT] + m.predictor(torch.stack([z0, z1], 1),
                                                    torch.zeros(O.shape[0], dtype=torch.long, device=dev),
                                                    effector_slot=PADDLE_SLOT)[:, BALL_SLOT]
            sigma = (z2[:, BALL_SLOT] - z1[:, BALL_SLOT]).detach().std().clamp_min(1e-3)
        # (1) DENSE occupancy supervision — weight the rare FLIPPED cells so the head
        # can't win by just copying the grid (the copy-trap behind low removal recall).
        occ_logit = bf.next_occ(O, bx, by)
        flip = ((O > 0.5) & (On < 0.5)).float()
        wcell = 1 + 30 * flip
        L_occ = (F.binary_cross_entropy_with_logits(occ_logit, On, reduction="none") * wcell).mean()
        # (2) brick-dependent bounce: correction MASKED to the brick region (gate-2 by
        # construction) and brick_hit transitions up-weighted (the occupancy-dependent signal).
        w = in_brick_region(bx, by).float()
        corr = bf.bounce_correction(z1[:, BALL_SLOT], O, bx, by) * w[:, None]
        pred_ball = frozen + corr
        hit = flip.any(dim=(1, 2)).float()                 # this transition broke a brick
        L_bounce = (((pred_ball - z2[:, BALL_SLOT].detach()) / sigma) ** 2).mean(-1)
        L_bounce = (L_bounce * (1 + 4 * w + 15 * hit)).mean()
        loss = L_occ + 0.5 * L_bounce
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 250 == 0:
            print(f"  step {step:4d} | loss {loss.item():.4f} | occ {L_occ.item():.4f} | bounce {L_bounce.item():.4f}")
    torch.save({"bf": bf.state_dict(), "config": cfg, "model_ckpt": model_ckpt}, save)
    print(f"saved {save}")


def coupling_check(model_ckpt, records_dir, steps=1500):
    """v2 PRECONDITION (not v2): is the occupancy->bounce coupling LEARNABLE at all, given
    the TRUE field and collision-ENRICHED data, teacher-forced? Discriminates:
      (1) bounce learnable from local field (frozen residual just couldn't access it) -> v2 works;
      (2) signal too rare even enriched -> v2 needs collision rebalancing, not just joint conditioning.
    Trains ONLY a coupling module (true local occupancy -> Δball-slot), 50/50 collision-enriched."""
    from torch.utils.data import WeightedRandomSampler
    dev = get_device()
    m, cfg = _load_frozen(model_ckpt, dev)
    ds = BrickDataset(load_records(records_dir, 50), stride=cfg["stride"])
    # collision = a brick removed in this transition (true grids)
    coll = np.array([bool((ds.grids[ep][t] != ds.grids[ep][t + cfg["stride"]]).any()) for ep, t in ds.index])
    nc, nn_ = coll.sum(), (~coll).sum()
    w = np.where(coll, 0.5 / max(nc, 1), 0.5 / max(nn_, 1))
    print(f"device={dev}; {len(ds)} transitions, {nc} collisions ({100*nc/len(ds):.2f}%) -> ENRICHED to 50%")
    sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), num_samples=steps * 128, replacement=True)
    loader = DataLoader(ds, batch_size=128, sampler=sampler)
    bf = BrickField(cfg["d_slot"]).to(dev)
    opt = torch.optim.Adam(bf.bounce.parameters(), lr=1e-3)         # train ONLY the coupling, harder lr
    it = iter(loader)
    for step in range(steps):
        o0, p0, o1, p1, o2, p2, bxy, O, On = next(it)
        O = O.to(dev); bx, by = bxy[:, 0].to(dev), bxy[:, 1].to(dev)
        with torch.no_grad():
            z0 = m.bind_cond(o0.to(dev), p0.to(dev)); z1 = m.bind_cond(o1.to(dev), p1.to(dev))
            z2 = m.bind_cond(o2.to(dev), p2.to(dev))
            frozen = z1[:, BALL_SLOT] + m.predictor(torch.stack([z0, z1], 1),
                                                    torch.zeros(O.shape[0], dtype=torch.long, device=dev),
                                                    effector_slot=PADDLE_SLOT)[:, BALL_SLOT]
            sigma = (z2[:, BALL_SLOT] - z1[:, BALL_SLOT]).std().clamp_min(1e-3)
        w_reg = in_brick_region(bx, by).float()[:, None]
        corr = bf.bounce_correction(z1[:, BALL_SLOT], O, bx, by) * w_reg    # TRUE field O
        pred = frozen + corr
        loss = (((pred - z2[:, BALL_SLOT].detach()) / sigma) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 300 == 0:
            print(f"  step {step:4d} | bounce-align {loss.item():.4f}")
    torch.save({"bf": bf.state_dict(), "config": cfg, "model_ckpt": model_ckpt}, "jepa/g2b_coupling.pt")
    # gate-4 counterfactual on the coupling-trained model (true grid)
    _gate4(m, bf, cfg, ds, dev, label="COUPLING-CHECK (true grid, collision-enriched)")


@torch.no_grad()
def _gate4(m, bf, cfg, ds, dev, label=""):
    from jepa.phaseb_rollout import fit_ball_readout
    Rball = fit_ball_readout(m, load_records("data/records,data/records_rand", 20), dev, cfg["stride"])
    n_val = len(ds) // 6
    _, va = torch.utils.data.random_split(ds, [len(ds) - n_val, n_val],
                                          generator=torch.Generator().manual_seed(0))
    vy_pres, vy_gap, n = [], [], 0
    for o0, p0, o1, p1, o2, p2, bxy, O, On in DataLoader(va, batch_size=256):
        bx, by = bxy[:, 0].to(dev), bxy[:, 1].to(dev)
        desc = (by > BTOP + 2 * BH) & (by < BTOP + BH * ROWS + BH) & (bx > BL) & (bx < BL + BW * COLS)
        if desc.sum() < 2:
            continue
        z0 = m.bind_cond(o0.to(dev), p0.to(dev)); z1 = m.bind_cond(o1.to(dev), p1.to(dev))
        frozen = z1[:, BALL_SLOT] + m.predictor(torch.stack([z0, z1], 1),
                                                torch.zeros(bx.shape[0], dtype=torch.long, device=dev),
                                                effector_slot=PADDLE_SLOT)[:, BALL_SLOT]
        col = ((bx - BL) / BW).long().clamp(0, COLS - 1); row = ((by - BTOP) / BH).long().clamp(0, ROWS - 1)
        Opres = O.to(dev).clone(); Ogap = O.to(dev).clone(); idx = torch.arange(bx.shape[0], device=dev)
        for rr in (row, (row + 1).clamp(0, ROWS - 1)):
            Opres[idx, rr, col] = 1.0; Ogap[idx, rr, col] = 0.0
        pres = frozen + bf.bounce_correction(z1[:, BALL_SLOT], Opres, bx, by)
        gap = frozen + bf.bounce_correction(z1[:, BALL_SLOT], Ogap, bx, by)
        y_now = Rball(z1[:, BALL_SLOT].cpu().numpy())[:, 1]
        d = desc.cpu().numpy()
        vy_pres += list((Rball(pres.cpu().numpy())[:, 1] - y_now)[d])
        vy_gap += list((Rball(gap.cpu().numpy())[:, 1] - y_now)[d]); n += int(d.sum())
    vp, vg = np.array(vy_pres), np.array(vy_gap)
    print(f"\nGATE 4 — {label} ({n} cases): present Δy {vp.mean():+.2f} vs gap {vg.mean():+.2f}  "
          f"sep(gap-present) {vg.mean()-vp.mean():+.2f}  frac(present<gap) {100*np.mean(vp<vg):.0f}%")
    ok = (vg.mean() - vp.mean()) > 0.5 and np.mean(vp < vg) > 0.6
    print("  -> POSSIBILITY (1): coupling LEARNABLE, v2 works." if ok else
          "  -> POSSIBILITY (2): still backwards even enriched+true-grid -> v2 needs collision REBALANCING, not just joint conditioning.")


@torch.no_grad()
def evaluate(ckpt, records_dir):
    dev = get_device()
    sd = torch.load(ckpt, map_location=dev); cfg = sd["config"]
    m, _ = _load_frozen(sd["model_ckpt"], dev)
    bf = BrickField(cfg["d_slot"]).to(dev); bf.load_state_dict(sd["bf"]); bf.eval()
    ds = BrickDataset(load_records(records_dir, 50), stride=cfg["stride"])
    n_val = len(ds) // 6
    _, va = torch.utils.data.random_split(ds, [len(ds) - n_val, n_val],
                                          generator=torch.Generator().manual_seed(0))
    print("=" * 64)
    # ---- GATE 2: no-regression (bounce correction ~0 OUTSIDE the brick region) ----
    corr_in, corr_out = [], []
    for o0, p0, o1, p1, o2, p2, bxy, O, On in DataLoader(va, batch_size=256):
        bx, by = bxy[:, 0].to(dev), bxy[:, 1].to(dev)
        z1 = m.bind_cond(o1.to(dev), p1.to(dev))
        wm = in_brick_region(bx, by).float()[:, None]      # correction is masked to the region
        corr = (bf.bounce_correction(z1[:, BALL_SLOT], O.to(dev), bx, by) * wm).norm(dim=-1).cpu().numpy()
        w = in_brick_region(bx, by).cpu().numpy().astype(bool)
        corr_in += list(corr[w]); corr_out += list(corr[~w])
    print(f"GATE 2 no-regression: bounce-correction ‖·‖  in-region {np.mean(corr_in):.3f}  "
          f"OUT-region {np.mean(corr_out):.4f}  (out should be ~0 -> core preserved)")
    g2 = np.mean(corr_out) < 0.1 * max(np.mean(corr_in), 1e-3)
    print(f"   {'PASS' if g2 else 'FAIL'} — out-of-region correction is {np.mean(corr_out)/max(np.mean(corr_in),1e-6)*100:.1f}% of in-region")

    # ---- GATE 3: brick_hit F1 from the DENSE occupancy head (one-step) ----
    P, Y = [], []
    for o0, p0, o1, p1, o2, p2, bxy, O, On in DataLoader(va, batch_size=256):
        bx, by = bxy[:, 0].to(dev), bxy[:, 1].to(dev); O = O.to(dev)
        prob = torch.sigmoid(bf.next_occ(O, bx, by))
        removed = ((O > 0.5) & (prob < 0.5)).any(dim=(1, 2)).cpu().numpy()      # predicted any brick removed
        truth = ((O.cpu().numpy() > 0.5) & (On.numpy() < 0.5)).any(axis=(1, 2))  # true removal
        P += list(removed); Y += list(truth)
    P, Y = np.array(P), np.array(Y)
    tp = (P & Y).sum(); fp = (P & ~Y).sum(); fn = (~P & Y).sum()
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1); f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    print(f"GATE 3 brick_hit (from dense occupancy): prec {prec:.2f} recall {rec:.2f} F1 {f1:.2f}  "
          f"(B-light ceiling 0.38; target >=0.6)")
    print(f"   {'PASS' if f1 > 0.6 else 'PARTIAL' if f1 > 0.38 else 'FAIL'}")

    # ---- GATE 4 (decisive): counterfactual collision — same ball, vary occupancy ----
    from jepa.phaseb_rollout import fit_ball_readout
    Rball = fit_ball_readout(m, load_records(records_dir, 20), dev, cfg["stride"])
    vy_pres, vy_gap, n = [], [], 0
    for o0, p0, o1, p1, o2, p2, bxy, O, On in DataLoader(va, batch_size=256):
        bx, by = bxy[:, 0].to(dev), bxy[:, 1].to(dev)
        # descending ball in the lower brick region (a bounce = vy reversal)
        desc = (by > BTOP + 2 * BH) & (by < BTOP + BH * ROWS + BH) & (bx > BL) & (bx < BL + BW * COLS)
        if desc.sum() < 2:
            continue
        z0 = m.bind_cond(o0.to(dev), p0.to(dev)); z1 = m.bind_cond(o1.to(dev), p1.to(dev))
        frozen = z1[:, BALL_SLOT] + m.predictor(torch.stack([z0, z1], 1),
                                                torch.zeros(bx.shape[0], dtype=torch.long, device=dev),
                                                effector_slot=PADDLE_SLOT)[:, BALL_SLOT]
        # counterfactual occupancy: brick PRESENT vs GAP at the ball's cell
        col = ((bx - BL) / BW).long().clamp(0, COLS - 1); row = ((by - BTOP) / BH).long().clamp(0, ROWS - 1)
        Opres = O.to(dev).clone(); Ogap = O.to(dev).clone()
        idx = torch.arange(bx.shape[0], device=dev)
        rb = (row + 1).clamp(0, ROWS - 1)                  # cell the descending ball heads into
        for rr in (row, rb):
            Opres[idx, rr, col] = 1.0; Ogap[idx, rr, col] = 0.0
        pres = frozen + bf.bounce_correction(z1[:, BALL_SLOT], Opres, bx, by)
        gap = frozen + bf.bounce_correction(z1[:, BALL_SLOT], Ogap, bx, by)
        y_now = Rball(z1[:, BALL_SLOT].cpu().numpy())[:, 1]
        vy_p = Rball(pres.cpu().numpy())[:, 1] - y_now
        vy_g = Rball(gap.cpu().numpy())[:, 1] - y_now
        d = desc.cpu().numpy()
        vy_pres += list(vy_p[d]); vy_gap += list(vy_g[d]); n += d.sum()
    vy_pres, vy_gap = np.array(vy_pres), np.array(vy_gap)
    print(f"GATE 4 counterfactual collision ({n} descending-ball cases):")
    print(f"   predicted Δy/step  brick PRESENT {vy_pres.mean():+.2f}  vs  GAP {vy_gap.mean():+.2f}"
          f"   (present should be < gap: bounce up vs continue down)")
    sep = vy_gap.mean() - vy_pres.mean()
    print(f"   field gates the bounce: PRESENT more upward than GAP by {sep:+.2f}px/step  "
          f"frac(present<gap) {100*np.mean(vy_pres < vy_gap):.0f}%")
    g4 = sep > 0.5 and np.mean(vy_pres < vy_gap) > 0.6
    print(f"   {'PASS' if g4 else 'FAIL'} — the occupancy field {'DRIVES' if g4 else 'does NOT drive'} the bounce")
    print("=" * 64)
    return dict(g2=g2, brick_f1=f1, g4_sep=sep)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", action="store_true")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--model-ckpt", default="jepa/entity_jepa_phaseB1_motion.pt")
    p.add_argument("--ckpt", default="jepa/g2b_brickfield.pt")
    p.add_argument("--records", default="data/records,data/records_rand")
    p.add_argument("--save", default="jepa/g2b_brickfield.pt")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--coupling-check", action="store_true")
    args = p.parse_args()
    if args.coupling_check:
        coupling_check(args.model_ckpt, args.records, steps=args.steps)
    elif args.train:
        train(args.model_ckpt, args.records, steps=args.steps, save=args.save)
    elif args.eval:
        evaluate(args.ckpt, args.records)
