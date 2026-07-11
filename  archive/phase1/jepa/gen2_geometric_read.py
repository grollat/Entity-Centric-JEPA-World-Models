"""
GEN2 coupling FIX — the 3×3 continuous residual-neighborhood read (diagnostic verdict: read-geometry-bound).

Replaces the single-point residual read with a 9-point continuous aperture around the ball's pixels-derived
position (mirrors BrickField.local_read but on the RESIDUAL map, continuous coords, NO grid row/col, NO
region mask, NO presence scalar). Routing is PINNED to the ball slot this pass (rung-3 scaffold, held).
Harness reconciled vs v2.1 on identical cases+metric, then the Stage-2 gate table + a REAL writeability test.

  python -m jepa.gen2_geometric_read
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import r2_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.train import get_device
from jepa.phaseb import BALL_SLOT, PADDLE_SLOT
from jepa.g2b_brickfield import _load_frozen, STACK, BL, BW, BTOP, BH, ROWS, COLS
from jepa.data import load_records
from jepa.g2b_v21 import load_replays, build_cases
from jepa.g2b_v21_full import fit_y_readout, V21
from jepa.g2b_precheck0 import geom_balance, materialize
from jepa.phaseb_rollout import fit_ball_readout
from jepa.residual_field import mask_residual, STATIC_POS

W, H, STRIDE = 200.0, 240.0, 3
MARGIN, LAM = 2.0, 0.5
APERTURE = 2.0 / 20.0                       # one conv1 feature-map cell in normalized coords (NOT brick pitch)
OFF3 = np.array([(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)], np.float32)   # (9,2)


def read_nbhd(res, center, a=APERTURE):
    """res (B,32,20,20), center (B,2) norm -> (B,9,32) continuous 3×3 aperture (geometry-preserving)."""
    off = torch.from_numpy(OFF3).to(res.device) * a
    grid = (center[:, None, :] + off[None])[:, :, None, :]
    return F.grid_sample(res, grid, align_corners=False, padding_mode="zeros")[..., 0].permute(0, 2, 1)


class GeomCoupling(nn.Module):
    def __init__(self, d, cres=32, npts=9, proj=0):
        super().__init__()
        self.proj = nn.Linear(cres, proj) if proj else None     # optional shared per-point bottleneck
        cin = (proj if proj else cres) * npts
        self.inj = nn.Sequential(nn.Linear(d + cin, 128), nn.ReLU(), nn.Linear(128, d))
        nn.init.zeros_(self.inj[-1].weight); nn.init.zeros_(self.inj[-1].bias)
        self.write = nn.Sequential(nn.Linear(cin, 64), nn.ReLU(), nn.Linear(64, 1))   # -> next-occ (dense target)

    def _flat(self, read9):
        r = self.proj(read9) if self.proj else read9
        return r.reshape(r.shape[0], -1)

    def corr(self, z1_slot, read9):
        return self.inj(torch.cat([z1_slot, self._flat(read9)], -1))

    def write_occ(self, read9):
        return self.write(self._flat(read9))[:, 0]


@torch.no_grad()
def _precompute(cases, reps, m, dev, stride, bs=64):
    """ball 3×3 residual read (N,9,32) + true O (N,6,8) + occ_now/occ_next at ball cell (writeability)."""
    reads, O, occ_now, occ_next = [], [], [], []
    obs_b, bn_b, pn_b, meta = [], [], [], []
    def flush():
        if not obs_b:
            return
        obs = torch.from_numpy(np.stack(obs_b)).to(dev)
        early, _ = m.cnn.forward_maps(obs)
        bn = torch.from_numpy(np.stack(bn_b).astype(np.float32)).to(dev)
        pn = torch.from_numpy(np.stack(pn_b).astype(np.float32)).to(dev)
        res = mask_residual(early, torch.stack([bn, pn], 1), rad=0)      # minimal mask: ball's own cell only
        reads.append(read_nbhd(res, bn).cpu().numpy())                  # 3×3 at the ball's CURRENT position
        obs_b.clear(); bn_b.clear(); pn_b.clear()
    for c in cases:
        ep, t = int(c["ep"]), int(c["t"]); f, s, g = reps[ep]; g = g.reshape(g.shape[0], ROWS, COLS)
        idx = [max(0, t - (STACK - 1 - k) * stride) for k in range(STACK)]
        obs_b.append(f[idx].astype(np.float32) / 255.0)
        bx, by, px = s[t]["ball"]["x"], s[t]["ball"]["y"], s[t]["paddle"]["x"]
        bn_b.append([bx / W * 2 - 1, by / H * 2 - 1]); pn_b.append([px / W * 2 - 1, 220 / H * 2 - 1])
        O.append(g[t].copy())
        col = int(np.clip((bx - BL) / BW, 0, COLS - 1)); row = int(np.clip((by - BTOP) / BH, 0, ROWS - 1))
        occ_now.append(g[t, row, col]); occ_next.append(g[min(t + stride, g.shape[0] - 1), row, col])
        if len(obs_b) >= bs:
            flush()
    flush()
    return (np.concatenate(reads), np.array(O, np.float32), np.array(occ_now, np.float32), np.array(occ_next, np.float32))


def _pb(pred_ball, z1_ball, vy, pres, Rball):
    y0 = Rball(z1_ball.cpu().numpy())[:, 1]; vp = Rball(pred_ball.cpu().numpy())[:, 1] - y0
    rev = np.sign(vp) != np.sign(vy)
    return float(np.mean(rev[pres])), float(np.mean(rev[~pres]))


def main(steps=2500, hd_cap=6000):
    dev = get_device(); m, cfg = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev); d = cfg["d_slot"]
    yread = fit_y_readout(m, dev, STRIDE); Rball = fit_ball_readout(m, load_records("data/records,data/records_rand", 20), dev, STRIDE)
    reps = load_replays("data/records_sparse", sparse=True, limit=260); ntr = 200
    tr_c = build_cases(reps[:ntr], STRIDE); hd_c = build_cases(reps[ntr:], STRIDE); bal = geom_balance(tr_c)
    if len(hd_c) > hd_cap:
        hd_c = hd_c[np.linspace(0, len(hd_c) - 1, hd_cap).astype(int)]
    print(f"geom-read: {len(bal)} train, {len(hd_c)} held-out · aperture a={APERTURE:.3f} (1 conv1 cell)")
    TR = materialize(tr_c[bal], reps[:ntr], m, dev, STRIDE); HD = materialize(hd_c, reps[ntr:], m, dev, STRIDE)
    rd_tr, Otr, onow_tr, onext_tr = _precompute(tr_c[bal], reps[:ntr], m, dev, STRIDE)
    rd_hd, Ohd, onow_hd, onext_hd = _precompute(hd_c, reps[ntr:], m, dev, STRIDE)
    for k in TR: TR[k] = TR[k].to(dev)
    for k in HD: HD[k] = HD[k].to(dev)
    rd_tr = torch.from_numpy(rd_tr).float().to(dev); rd_hd = torch.from_numpy(rd_hd).float().to(dev)
    onext_tr_t = torch.from_numpy(onext_tr).to(dev)
    gc = GeomCoupling(d).to(dev); opt = torch.optim.Adam(gc.parameters(), lr=1e-3)
    sig = (TR["z2"] - TR["z1"]).std().clamp_min(1e-3); n = TR["z1"].shape[0]
    for step in range(steps):
        bi = torch.randint(0, n, (256,), device=dev); act = torch.zeros(256, dtype=torch.long, device=dev)
        corr = gc.corr(TR["z1"][bi][:, BALL_SLOT], rd_tr[bi])           # routing PINNED to ball slot
        z1m = TR["z1"][bi].clone(); z1m[:, BALL_SLOT] = z1m[:, BALL_SLOT] + corr
        full = TR["z1"][bi] + m.predictor(torch.stack([TR["z0"][bi], z1m], 1), act, effector_slot=PADDLE_SLOT)
        L_pred = (((full - TR["z2"][bi]) / sig) ** 2).mean()
        pred = full[:, BALL_SLOT]; dy = yread(pred) - yread(TR["z1"][bi][:, BALL_SLOT]); rev = -dy * torch.sign(TR["vy"][bi]); pres = TR["present"][bi]
        L_gate = (pres * F.relu(MARGIN - rev) + (1 - pres) * F.relu(MARGIN + rev)).mean()
        # writeability: DENSE next-state target (every case), flip-weighted (G2b trap fix)
        wp = gc.write_occ(rd_tr[bi]); flip = ((onext_tr_t[bi] < 0.5) & (TR["present"][bi] > 0)).float()
        L_write = (F.binary_cross_entropy_with_logits(wp, onext_tr_t[bi], reduction="none") * (1 + 30 * flip)).mean()
        (L_pred + LAM * L_gate + L_write).backward(); opt.step(); opt.zero_grad()
        if step % 500 == 0:
            print(f"  step {step:4d} | pred {L_pred.item():.3f} gate {L_gate.item():.3f} write {L_write.item():.3f}")
    # ---- gates ----
    act = torch.zeros(HD["z1"].shape[0], dtype=torch.long, device=dev); pres = HD["present"].cpu().numpy() > 0.5; vy = HD["vy"].cpu().numpy()
    with torch.no_grad():
        corr = gc.corr(HD["z1"][:, BALL_SLOT], rd_hd); z1m = HD["z1"].clone(); z1m[:, BALL_SLOT] = z1m[:, BALL_SLOT] + corr
        full = HD["z1"] + m.predictor(torch.stack([HD["z0"], z1m], 1), act, effector_slot=PADDLE_SLOT)
        wp = torch.sigmoid(gc.write_occ(rd_hd)).cpu().numpy()
    pb3, gh3 = _pb(full[:, BALL_SLOT], HD["z1"][:, BALL_SLOT], vy, pres, Rball)
    # writeability: predict next-occ at ball cell (dense), R² + flip recall
    w_r2 = r2_score(onext_hd, wp); flips = (onext_hd < 0.5) & (onow_hd > 0.5)
    w_flip_recall = float(np.mean(wp[flips] < 0.5)) if flips.sum() > 3 else float("nan")
    # ---- harness reconcile: v2.1 on the SAME cases + SAME metric ----
    v21 = V21(d).to(dev); v21.load_state_dict(torch.load("jepa/g2b_v2.1.pt", map_location=dev)["v2"]); v21.eval()
    with torch.no_grad():
        Oh = torch.from_numpy(Ohd).to(dev)
        predv = v21.pred_ball(m, HD["z0"], HD["z1"], Oh, HD["bx"], HD["by"], act)
    pbv, ghv = _pb(predv, HD["z1"][:, BALL_SLOT], vy, pres, Rball)
    # ---- routing-if-free (report only): which slot would the coupling argmax to ----
    route = _routing_if_free(gc, m, HD, hd_c, reps[ntr:], dev)
    print("=" * 76)
    print(f"GEN2 3×3 RESIDUAL READ — coupling (routing PINNED to ball; {int(pres.sum())} present / {len(pres)})")
    print(f"  HARNESS RECONCILE (same cases+metric): v2.1 hand-grid present-bounce {pbv:.2f} ghost {ghv:.3f}")
    print(f"  3×3 residual:                          present-bounce {pb3:.2f} ghost {gh3:.3f}   (bar ≥0.75, or ≈ v2.1-on-harness)")
    print(f"  WRITEABILITY (dense next-state): next-occ R² {w_r2:.2f} · flip-recall {w_flip_recall:.2f} (ref ~0.98)")
    print(f"  ROUTING-IF-FREE (report, not gated): per-slot effect " + " ".join(f"s{k}={route[k]:.2f}" for k in range(5)) + f" -> argmax {int(np.argmax(route))} (ball={BALL_SLOT})")
    bounce = "BANKED" if pb3 >= min(0.75, pbv - 0.02) and gh3 <= 0.06 else ("BORDERLINE" if pb3 >= 0.70 else "SHORT")
    print(f"  VERDICT: bounce {bounce} (vs v2.1-on-harness {pbv:.2f}) · write {'ok' if w_r2 >= 0.9 else 'weak'} · routing pinned (rung-3 held)")
    print("=" * 76)
    np.savez("results/gen2_3x3_gate.npz", pb3=pb3, gh3=gh3, pbv=pbv, ghv=ghv, w_r2=w_r2, w_flip_recall=w_flip_recall, route=route, aperture=APERTURE)
    np.savez("results/gen2_harness_reconcile.npz", v21_pb=pbv, v21_gh=ghv, geom_pb=pb3, geom_gh=gh3)
    torch.save({"gc": gc.state_dict(), "config": cfg}, "jepa/gen2_geom_coupling.pt")


@torch.no_grad()
def _routing_if_free(gc, m, HD, hd_c, reps, dev, cap=400):
    """report which slot the coupling effect would argmax to if NOT pinned: read 3×3 at each slot's
    position, apply the ball-trained coupling, |corr| per slot. Diagnostic only."""
    pres_idx = np.nonzero(HD["present"].cpu().numpy() > 0.5)[0][:cap]
    if len(pres_idx) < 5:
        return np.zeros(5)
    # slot positions: ball, paddle (from cases), static fixed
    eff = np.zeros(5)
    obs_list, bn_list, pn_list = [], [], []
    for i in pres_idx:
        c = hd_c[i]; ep, t = int(c["ep"]), int(c["t"]); f, s, _g = reps[ep]
        idx = [max(0, t - (STACK - 1 - k) * STRIDE) for k in range(STACK)]
        obs_list.append(f[idx].astype(np.float32) / 255.0)
        bn_list.append([s[t]["ball"]["x"] / W * 2 - 1, s[t]["ball"]["y"] / H * 2 - 1]); pn_list.append([s[t]["paddle"]["x"] / W * 2 - 1, 220 / H * 2 - 1])
    obs = torch.from_numpy(np.stack(obs_list)).to(dev); early, _ = m.cnn.forward_maps(obs)
    bn = torch.from_numpy(np.stack(bn_list).astype(np.float32)).to(dev); pn = torch.from_numpy(np.stack(pn_list).astype(np.float32)).to(dev)
    res = mask_residual(early, torch.stack([bn, pn], 1), rad=0)
    sp = torch.cat([bn[:, None], pn[:, None], STATIC_POS.to(dev)[None].expand(len(pres_idx), -1, -1)], 1)
    zslots = HD["z1"][torch.from_numpy(pres_idx).to(dev)]
    for k in range(5):
        r9 = read_nbhd(res, sp[:, k]); eff[k] = gc.corr(zslots[:, k], r9).norm(dim=-1).mean().item()
    return eff


if __name__ == "__main__":
    import argparse
    a = argparse.ArgumentParser(); a.add_argument("--steps", type=int, default=2500); ar = a.parse_args()
    main(steps=ar.steps)
