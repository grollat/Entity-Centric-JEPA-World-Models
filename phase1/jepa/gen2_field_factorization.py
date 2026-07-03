"""
GEN2 field construction — subtraction vs full-scene, settled by measurement.

The entity-mask (zeroing the entity neighbourhood) exists to enforce FACTORIZATION: keep entity info OUT
of the field so the predictor must route entity dynamics through the SLOTS. But the mask makes a HOLE at
the contact zone (confounds writeability). Question: is hard subtraction the only way to keep slots
load-bearing, or can the field be (nearly) the whole scene without slots going decorative?

Every variant is scored on TWO axes (held-out, pre-registered):
  CAPABILITY     present-bounce ≥ baseline-on-harness · ghost ≤ 0.06 · writeability R² (entered cell, un-confounded)
  FACTORIZATION  slot-reliance: zero the slots -> prediction MUST collapse. ratio = err(slots=0)/err(intact).
                 if zeroing slots barely hurts, the predictor reads the entity off the FIELD = decorative slots = FAIL.

Variants: V3 full map no-mask (trivial, high leak risk) -> V1 capacity bottleneck k≤4 -> V2 inpaint (high cost).
Stop at the first that clears BOTH. Routing pinned to ball; field construction is the only variable.

  python -m jepa.gen2_field_factorization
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
from jepa.residual_field import mask_residual
from jepa.gen2_geometric_read import read_nbhd, GeomCoupling, APERTURE

W, H, STRIDE = 200.0, 240.0, 3
MARGIN, LAM = 2.0, 0.5


def _cell(bx, by):
    return int(np.clip((by - BTOP) / BH, 0, ROWS - 1)), int(np.clip((bx - BL) / BW, 0, COLS - 1))


@torch.no_grad()
def _precompute(cases, reps, m, dev, stride, bs=64):
    """per case: 3×3 ball read of the FULL map and the MASKED map; entered-cell occ now/next
    (writeability, un-confounded); true next ball (slot-reliance); true grid O (harness reconcile)."""
    rd_full, rd_mask, oe_now, oe_next, nextball, Ogrid = [], [], [], [], [], []
    obs_b, bn_b, pn_b = [], [], []
    def flush():
        if not obs_b:
            return
        obs = torch.from_numpy(np.stack(obs_b)).to(dev); early, _ = m.cnn.forward_maps(obs)
        bn = torch.from_numpy(np.stack(bn_b).astype(np.float32)).to(dev)
        pn = torch.from_numpy(np.stack(pn_b).astype(np.float32)).to(dev)
        res_m = mask_residual(early, torch.stack([bn, pn], 1), rad=0)
        rd_full.append(read_nbhd(early, bn).cpu().numpy())          # V3/V1: full map, NO mask
        rd_mask.append(read_nbhd(res_m, bn).cpu().numpy())          # baseline: hard subtraction
        obs_b.clear(); bn_b.clear(); pn_b.clear()
    for c in cases:
        ep, t = int(c["ep"]), int(c["t"]); f, s, g = reps[ep]; g = g.reshape(g.shape[0], ROWS, COLS)
        idx = [max(0, t - (STACK - 1 - k) * stride) for k in range(STACK)]
        obs_b.append(f[idx].astype(np.float32) / 255.0)
        bx, by, px = s[t]["ball"]["x"], s[t]["ball"]["y"], s[t]["paddle"]["x"]
        bxp, byp = s[max(0, t - stride)]["ball"]["x"], s[max(0, t - stride)]["ball"]["y"]
        bn_b.append([bx / W * 2 - 1, by / H * 2 - 1]); pn_b.append([px / W * 2 - 1, 220 / H * 2 - 1])
        # ENTERED cell (extrapolate one step) — the brick the ball erases; visible in the unmasked 3×3
        er, ec = _cell(2 * bx - bxp, 2 * by - byp)
        oe_now.append(g[t, er, ec]); oe_next.append(g[min(t + stride, g.shape[0] - 1), er, ec])
        tn = s[min(t + stride, len(s) - 1)]["ball"]; nextball.append([tn["x"], tn["y"]]); Ogrid.append(g[t].copy())
        if len(obs_b) >= bs:
            flush()
    flush()
    return (np.concatenate(rd_full), np.concatenate(rd_mask), np.array(oe_now, np.float32),
            np.array(oe_next, np.float32), np.array(nextball, np.float32), np.array(Ogrid, np.float32))


def _two_axis(gc, rd, D, m, Rball, dev, kproj=0):
    """score CAPABILITY (present-bounce, ghost, writeability) + FACTORIZATION (slot-reliance)."""
    HD = D["HD"]; pres = HD["present"].cpu().numpy() > 0.5; vy = HD["vy"].cpu().numpy()
    act = torch.zeros(HD["z1"].shape[0], dtype=torch.long, device=dev)
    with torch.no_grad():
        corr = gc.corr(HD["z1"][:, BALL_SLOT], rd)
        z1m = HD["z1"].clone(); z1m[:, BALL_SLOT] = z1m[:, BALL_SLOT] + corr
        full = HD["z1"] + m.predictor(torch.stack([HD["z0"], z1m], 1), act, effector_slot=PADDLE_SLOT)
        wp = torch.sigmoid(gc.write_occ(rd)).cpu().numpy()
        # slot-reliance: zero the slots, keep the field correction -> prediction must collapse
        z1z = torch.zeros_like(HD["z1"]); z1z[:, BALL_SLOT] = corr
        full0 = m.predictor(torch.stack([torch.zeros_like(HD["z0"]), z1z], 1), act, effector_slot=PADDLE_SLOT)
    nb = D["nextball_hd"]
    pred_i = Rball(full[:, BALL_SLOT].cpu().numpy()); pred_0 = Rball(full0[:, BALL_SLOT].cpu().numpy())
    err_i = np.mean(np.linalg.norm(pred_i - nb, axis=1)); err_0 = np.mean(np.linalg.norm(pred_0 - nb, axis=1))
    reliance = err_0 / max(err_i, 1e-6)
    y0 = Rball(HD["z1"][:, BALL_SLOT].cpu().numpy())[:, 1]; vp = pred_i[:, 1] - y0
    rev = np.sign(vp) != np.sign(vy); pb = float(np.mean(rev[pres])); gh = float(np.mean(rev[~pres]))
    w_r2 = r2_score(D["oenext_hd"], wp)
    return dict(pb=pb, gh=gh, w_r2=w_r2, reliance=reliance, err_i=err_i, err_0=err_0)


def _train(rd_tr, D, m, yread, dev, d, kproj=0, steps=2500):
    gc = GeomCoupling(d, proj=kproj).to(dev); opt = torch.optim.Adam(gc.parameters(), lr=1e-3)
    TR = D["TR"]; sig = (TR["z2"] - TR["z1"]).std().clamp_min(1e-3); n = TR["z1"].shape[0]
    onext = D["oenext_tr"]
    for step in range(steps):
        bi = torch.randint(0, n, (256,), device=dev); act = torch.zeros(256, dtype=torch.long, device=dev)
        corr = gc.corr(TR["z1"][bi][:, BALL_SLOT], rd_tr[bi])
        z1m = TR["z1"][bi].clone(); z1m[:, BALL_SLOT] = z1m[:, BALL_SLOT] + corr
        full = TR["z1"][bi] + m.predictor(torch.stack([TR["z0"][bi], z1m], 1), act, effector_slot=PADDLE_SLOT)
        L_pred = (((full - TR["z2"][bi]) / sig) ** 2).mean()
        pred = full[:, BALL_SLOT]; dy = yread(pred) - yread(TR["z1"][bi][:, BALL_SLOT]); rev = -dy * torch.sign(TR["vy"][bi]); pres = TR["present"][bi]
        L_gate = (pres * F.relu(MARGIN - rev) + (1 - pres) * F.relu(MARGIN + rev)).mean()
        wp = gc.write_occ(rd_tr[bi]); flip = ((onext[bi] < 0.5) & (TR["present"][bi] > 0)).float()
        L_write = (F.binary_cross_entropy_with_logits(wp, onext[bi], reduction="none") * (1 + 30 * flip)).mean()
        (L_pred + LAM * L_gate + L_write).backward(); opt.step(); opt.zero_grad()
    return gc


def main(steps=2500, hd_cap=6000):
    dev = get_device(); m, cfg = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev); d = cfg["d_slot"]
    yread = fit_y_readout(m, dev, STRIDE); Rball = fit_ball_readout(m, load_records("data/records,data/records_rand", 20), dev, STRIDE)
    reps = load_replays("data/records_sparse", sparse=True, limit=260); ntr = 200
    tr_c = build_cases(reps[:ntr], STRIDE); hd_c = build_cases(reps[ntr:], STRIDE); bal = geom_balance(tr_c)
    if len(hd_c) > hd_cap:
        hd_c = hd_c[np.linspace(0, len(hd_c) - 1, hd_cap).astype(int)]
    print(f"field-factorization: {len(bal)} train, {len(hd_c)} held-out")
    TR = materialize(tr_c[bal], reps[:ntr], m, dev, STRIDE); HD = materialize(hd_c, reps[ntr:], m, dev, STRIDE)
    for k in TR: TR[k] = TR[k].to(dev)
    for k in HD: HD[k] = HD[k].to(dev)
    rf_tr, rm_tr, oen_tr, oenx_tr, nb_tr, _O = _precompute(tr_c[bal], reps[:ntr], m, dev, STRIDE)
    rf_hd, rm_hd, oen_hd, oenx_hd, nb_hd, Ohd = _precompute(hd_c, reps[ntr:], m, dev, STRIDE)
    D = dict(TR=TR, HD=HD, oenext_tr=torch.from_numpy(oenx_tr).to(dev), oenext_hd=oenx_hd, nextball_hd=nb_hd)
    rf_tr = torch.from_numpy(rf_tr).float().to(dev); rf_hd = torch.from_numpy(rf_hd).float().to(dev)
    rm_tr = torch.from_numpy(rm_tr).float().to(dev); rm_hd = torch.from_numpy(rm_hd).float().to(dev)
    rows = {}

    # ---- STAGE 0: baseline = the CURRENT hard-subtraction coupling -> slot-reliance yardstick ----
    base = GeomCoupling(d).to(dev); base.load_state_dict(torch.load("jepa/gen2_geom_coupling.pt", map_location=dev)["gc"]); base.eval()
    rows["baseline(mask)"] = _two_axis(base, rm_hd, D, m, Rball, dev)
    base_reliance = rows["baseline(mask)"]["reliance"]
    np.savez("results/gen2_slotreliance_baseline.npz", **rows["baseline(mask)"])

    # ---- STAGE 1: V3 full-scene, NO mask ----
    v3 = _train(rf_tr, D, m, yread, dev, d, kproj=0, steps=steps); rows["V3(full,no-mask)"] = _two_axis(v3, rf_hd, D, m, Rball, dev)
    np.savez("results/gen2_V3_fullscene.npz", **rows["V3(full,no-mask)"])
    v3_pass_cap = rows["V3(full,no-mask)"]["pb"] >= 0.85 and rows["V3(full,no-mask)"]["gh"] <= 0.06
    v3_factor_ok = rows["V3(full,no-mask)"]["reliance"] >= 0.6 * base_reliance   # slots still load-bearing

    # ---- STAGE 2: V1 capacity bottleneck (only if V3 leaked) ----
    if v3_pass_cap and not v3_factor_ok:
        for kp in [1, 2, 4]:
            v1 = _train(rf_tr, D, m, yread, dev, d, kproj=kp, steps=steps)
            rows[f"V1(k={kp})"] = _two_axis(v1, rf_hd, D, m, Rball, dev, kproj=kp)
        np.savez("results/gen2_V1_bottleneck.npz", **{k: v for k, v in rows.items() if k.startswith("V1")})

    print("=" * 92)
    print("GEN2 FIELD FACTORIZATION — two-axis gate (capability × slot-reliance)")
    print(f"  slot-reliance baseline (mask) = {base_reliance:.2f}  (err_slots0 {rows['baseline(mask)']['err_0']:.0f}px / err_intact {rows['baseline(mask)']['err_i']:.0f}px)")
    print(f"  {'variant':<20}{'present-bounce':>14}{'ghost':>8}{'write-R²':>10}{'slot-reliance':>15}{'verdict':>12}")
    for name, r in rows.items():
        cap = r["pb"] >= 0.85 and r["gh"] <= 0.06
        fac = r["reliance"] >= 0.6 * base_reliance
        v = "PASS BOTH" if (cap and fac) else ("LEAK(slots✗)" if cap else ("cap✗" if fac else "FAIL"))
        print(f"  {name:<20}{r['pb']:>14.2f}{r['gh']:>8.3f}{r['w_r2']:>10.2f}{r['reliance']:>13.2f}×{v:>12}")
    print("=" * 92)


if __name__ == "__main__":
    import argparse
    a = argparse.ArgumentParser(); a.add_argument("--steps", type=int, default=2500); ar = a.parse_args()
    main(steps=ar.steps)
