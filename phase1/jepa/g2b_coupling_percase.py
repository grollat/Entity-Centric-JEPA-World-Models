"""Extract the PER-CASE gate-4 distribution behind the coupling-check's aggregate
(present Δy -4.18 vs gap -0.27, sep +3.90, frac(present<gap) 60%).

Mirrors jepa.g2b_brickfield._gate4 EXACTLY (same val split seed=0, same descending
filter, same counterfactual row toggling) but, instead of printing only the mean,
dumps every case's (vp, vg, delta=vg-vp) plus the ball geometry so the SHAPE of the
60% can be read. No retraining — loads the saved jepa/g2b_coupling.pt.
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.models import EntityJEPA
from jepa.phaseb import BALL_SLOT, PADDLE_SLOT
from jepa.data import load_records
from jepa.g2b_brickfield import (BrickField, BrickDataset, _load_frozen,
                                 BL, BW, BTOP, BH, ROWS, COLS, W, H)

dev = torch.device("cpu")
torch.manual_seed(0); np.random.seed(0)

sd = torch.load("jepa/g2b_coupling.pt", map_location=dev)
cfg = sd["config"]
m, _ = _load_frozen(sd["model_ckpt"], dev)
bf = BrickField(cfg["d_slot"]).to(dev); bf.load_state_dict(sd["bf"]); bf.eval()

ds = BrickDataset(load_records("data/records,data/records_rand", 50), stride=cfg["stride"])
n_val = len(ds) // 6
_, va = torch.utils.data.random_split(ds, [len(ds) - n_val, n_val],
                                      generator=torch.Generator().manual_seed(0))

from jepa.phaseb_rollout import fit_ball_readout
# fit the readout ONCE (shuffle=True inside -> fix global seed above for reproducibility)
Rball = fit_ball_readout(m, load_records("data/records,data/records_rand", 20), dev, cfg["stride"])

from torch.utils.data import DataLoader
vp_all, vg_all, by_all, bx_all, row_all, col_all, fric_all = [], [], [], [], [], [], []
ynow_all = []
with torch.no_grad():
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
        rb = (row + 1).clamp(0, ROWS - 1)
        for rr in (row, rb):
            Opres[idx, rr, col] = 1.0; Ogap[idx, rr, col] = 0.0
        pres = frozen + bf.bounce_correction(z1[:, BALL_SLOT], Opres, bx, by)
        gap = frozen + bf.bounce_correction(z1[:, BALL_SLOT], Ogap, bx, by)
        y_now = Rball(z1[:, BALL_SLOT].cpu().numpy())[:, 1]
        vy_p = Rball(pres.cpu().numpy())[:, 1] - y_now
        vy_g = Rball(gap.cpu().numpy())[:, 1] - y_now
        d = desc.cpu().numpy()
        vp_all += list(vy_p[d]); vg_all += list(vy_g[d])
        by_all += list(by.cpu().numpy()[d]); bx_all += list(bx.cpu().numpy()[d])
        row_all += list(row.cpu().numpy()[d]); col_all += list(col.cpu().numpy()[d])
        ynow_all += list(y_now[d])
        # fractional position within the cell row the ball is heading into (0..1)
        frac = ((by.cpu().numpy() - BTOP) / BH) % 1.0
        fric_all += list(frac[d])

vp = np.array(vp_all); vg = np.array(vg_all); delta = vg - vp
by = np.array(by_all); bx = np.array(bx_all)
row = np.array(row_all); col = np.array(col_all); frac = np.array(fric_all)
np.savez("results/g2b_coupling_percase.npz", vp=vp, vg=vg, delta=delta,
         by=by, bx=bx, row=row, col=col, frac=frac)

n = len(delta)
print(f"=== reproduced aggregate ({n} cases) ===")
print(f"present Δy {vp.mean():+.2f}  gap Δy {vg.mean():+.2f}  sep {vg.mean()-vp.mean():+.2f}  "
      f"frac(present<gap) {100*np.mean(vp<vg):.0f}%   [logged: -4.18 / -0.27 / +3.90 / 60%]")

print("\n=== per-case delta = vg - vp  (>0 means present bounces up more = CORRECT) ===")
qs = [0,1,5,10,25,50,75,90,95,99,100]
print("percentiles:", {q: round(float(np.percentile(delta,q)),2) for q in qs})
print(f"mean {delta.mean():+.2f}  median {np.median(delta):+.2f}  std {delta.std():.2f}")
print(f"frac>0 {100*np.mean(delta>0):.1f}%   frac in (-0.5,0.5) [dead] {100*np.mean(np.abs(delta)<0.5):.1f}%   "
      f"frac<-0.5 [backwards] {100*np.mean(delta<-0.5):.1f}%   frac>2 [strong-correct] {100*np.mean(delta>2):.1f}%")

# histogram
edges = np.array([-1e9,-8,-4,-2,-1,-0.5,0,0.5,1,2,4,8,1e9])
labels = ["<-8","-8..-4","-4..-2","-2..-1","-1..-.5","-.5..0","0..0.5",".5..1","1..2","2..4","4..8",">8"]
h,_ = np.histogram(delta, edges)
print("\nhistogram of delta:")
for lab,c in zip(labels,h):
    print(f"  {lab:>8} | {c:5d} {'#'*int(60*c/max(h.max(),1))}")

# how much of the positive MEAN is carried by the strong tail?
order = np.argsort(delta)
contrib = delta[order]
print(f"\nmass concentration: top 10% of cases by delta contribute "
      f"{100*delta[delta>=np.percentile(delta,90)].sum()/delta.sum():.0f}% of total separation-sum")
print(f"                    bottom 40% (the non-positive-ish mode) mean delta "
      f"{delta[delta<=np.percentile(delta,40)].mean():+.2f}")

# is the failing mode a geometric subset? split by correct vs not
good = delta > 0.5; bad = delta <= 0.5
def desc_stats(mask, name):
    print(f"  {name:12} n={mask.sum():4d}  by[mean]{by[mask].mean():6.1f}  "
          f"row{np.bincount(row[mask],minlength=ROWS)}  "
          f"col-edge%{100*np.mean((col[mask]==0)|(col[mask]==COLS-1)):4.0f}  "
          f"frac-in-cell{frac[mask].mean():.2f}")
print("\n=== geometry of correct (delta>0.5) vs dead/backwards (delta<=0.5) ===")
desc_stats(good, "correct")
desc_stats(bad, "dead/backwd")
