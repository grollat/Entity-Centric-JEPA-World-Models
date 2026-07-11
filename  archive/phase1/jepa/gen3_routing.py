"""
RUNG 3 — learned field routing (remove the BALL_SLOT pin).

The last scaffold: the field is read at the ball's position and injected into the ball slot, both named.
Rung 3 makes 'which entity queries the field' EMERGE: ONE SHARED coupling applied to EVERY slot (same
weights), each slot queries the field at its OWN position from its OWN content, correction injected into
its OWN slot. No BALL_SLOT, no naming, no region mask. Routing must emerge — the ball's read dominates by
argmax without being told. (When freed naively before, it mis-routed to the paddle — 2.21 vs 1.07.)

Gates: routing-argmax-on-ball ≥90% of contact cases · no-regression (bounce ≥0.88, ghost ≤0.06,
slot-reliance ≥ baseline). Field = banked full-scene conv residual; frozen core; train only the shared fn.

  python -m jepa.gen3_routing
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import r2_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.train import get_device
from jepa.phaseb import BALL_SLOT, PADDLE_SLOT
from jepa.g2b_brickfield import _load_frozen, STACK
from jepa.data import load_records
from jepa.g2b_v21 import load_replays, build_cases
from jepa.g2b_v21_full import fit_y_readout
from jepa.g2b_precheck0 import geom_balance, materialize
from jepa.phaseb_rollout import fit_ball_readout
from jepa.gen2_geometric_read import read_nbhd, GeomCoupling
from jepa.residual_field import STATIC_POS

W, H, STRIDE = 200.0, 240.0, 3
MARGIN, LAM = 2.0, 0.5
NSLOT = 5


@torch.no_grad()
def _precompute(cases, reps, m, dev, stride, bs=48, mask=False):
    """3×3 read at EVERY slot's own position (N,5,9,32) + true next ball (slot-reliance).
    mask=False: full-scene field. mask=True: Stage-3.1 substrate check — zero the entity cells so a slot
    can't read its OWN entity (paddle-reads-paddle is the mis-route cause)."""
    from jepa.residual_field import mask_residual
    reads, nextball = [], []
    obs_b, sp_b = [], []
    def flush():
        if not obs_b:
            return
        obs = torch.from_numpy(np.stack(obs_b)).to(dev); early, _ = m.cnn.forward_maps(obs)
        sp = torch.from_numpy(np.stack(sp_b).astype(np.float32)).to(dev)                       # (B,5,2) slot positions
        field = mask_residual(early, sp[:, :2], rad=0) if mask else early                      # mask ball+paddle cells
        r = torch.stack([read_nbhd(field, sp[:, k]) for k in range(NSLOT)], 1)                 # (B,5,9,32)
        reads.append(r.cpu().numpy()); obs_b.clear(); sp_b.clear()
    for c in cases:
        ep, t = int(c["ep"]), int(c["t"]); f, s, _g = reps[ep]
        idx = [max(0, t - (STACK - 1 - k) * stride) for k in range(STACK)]
        obs_b.append(f[idx].astype(np.float32) / 255.0)
        bn = [s[t]["ball"]["x"] / W * 2 - 1, s[t]["ball"]["y"] / H * 2 - 1]
        pn = [s[t]["paddle"]["x"] / W * 2 - 1, 220 / H * 2 - 1]
        sp_b.append(np.concatenate([[bn, pn], STATIC_POS.numpy()], 0))          # ball, paddle, 3 static
        tn = s[min(t + stride, len(s) - 1)]["ball"]; nextball.append([tn["x"], tn["y"]])
        if len(obs_b) >= bs:
            flush()
    flush()
    return np.concatenate(reads), np.array(nextball, np.float32)


def _routing_argmax(gc, reads, z1, pres):
    """per-slot correction magnitude on CONTACT cases -> fraction where argmax = ball slot."""
    with torch.no_grad():
        corr = torch.stack([gc.corr(z1[:, k], reads[:, k]) for k in range(NSLOT)], 1)   # (N,5,d)
    mag = corr.norm(dim=-1).cpu().numpy()                                                # (N,5)
    arg = mag[pres].argmax(1)
    return float(np.mean(arg == BALL_SLOT)), mag[pres].mean(0)


def main(steps=2500, hd_cap=6000, mask=False):
    dev = get_device(); m, cfg = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev); d = cfg["d_slot"]
    yread = fit_y_readout(m, dev, STRIDE); Rball = fit_ball_readout(m, load_records("data/records,data/records_rand", 20), dev, STRIDE)
    reps = load_replays("data/records_sparse", sparse=True, limit=260); ntr = 200
    tr_c = build_cases(reps[:ntr], STRIDE); hd_c = build_cases(reps[ntr:], STRIDE); bal = geom_balance(tr_c)
    if len(hd_c) > hd_cap:
        hd_c = hd_c[np.linspace(0, len(hd_c) - 1, hd_cap).astype(int)]
    print(f"rung3: {len(bal)} train, {len(hd_c)} held-out")
    TR = materialize(tr_c[bal], reps[:ntr], m, dev, STRIDE); HD = materialize(hd_c, reps[ntr:], m, dev, STRIDE)
    for k in TR: TR[k] = TR[k].to(dev)
    for k in HD: HD[k] = HD[k].to(dev)
    rd_tr, _nb = _precompute(tr_c[bal], reps[:ntr], m, dev, STRIDE, mask=mask); rd_hd, nb_hd = _precompute(hd_c, reps[ntr:], m, dev, STRIDE, mask=mask)
    rd_tr = torch.from_numpy(rd_tr).float().to(dev); rd_hd = torch.from_numpy(rd_hd).float().to(dev)
    presT = TR["present"]; presH = HD["present"].cpu().numpy() > 0.5

    # ---- STAGE 0: reproduce the mis-route with the existing BALL-trained coupling ----
    base = GeomCoupling(d).to(dev); base.load_state_dict(torch.load("jepa/gen2_geom_coupling.pt", map_location=dev)["gc"]); base.eval()
    ball0, mag0 = _routing_argmax(base, rd_hd, HD["z1"], presH)
    print(f"STAGE 0  mis-route baseline (ball-trained coupling, freed): argmax-on-ball {100*ball0:.0f}%  per-slot " + " ".join(f"s{k}={mag0[k]:.2f}" for k in range(NSLOT)))

    # ---- STAGE 1: train ONE shared coupling over ALL slots ----
    gc = GeomCoupling(d).to(dev); opt = torch.optim.Adam(gc.parameters(), lr=1e-3)
    sig = (TR["z2"] - TR["z1"]).std().clamp_min(1e-3); n = TR["z1"].shape[0]
    for step in range(steps):
        bi = torch.randint(0, n, (256,), device=dev); act = torch.zeros(256, dtype=torch.long, device=dev)
        corr = torch.stack([gc.corr(TR["z1"][bi][:, k], rd_tr[bi][:, k]) for k in range(NSLOT)], 1)   # SHARED over slots
        z1m = TR["z1"][bi] + corr                                            # inject into EACH slot's own slot
        full = TR["z1"][bi] + m.predictor(torch.stack([TR["z0"][bi], z1m], 1), act, effector_slot=PADDLE_SLOT)
        L_pred = (((full - TR["z2"][bi]) / sig) ** 2).mean()                 # all-slot pred -> nulls useless corrs
        pred = full[:, BALL_SLOT]; dy = yread(pred) - yread(TR["z1"][bi][:, BALL_SLOT]); rev = -dy * torch.sign(TR["vy"][bi]); pres = presT[bi]
        L_gate = (pres * F.relu(MARGIN - rev) + (1 - pres) * F.relu(MARGIN + rev)).mean()
        (L_pred + LAM * L_gate).backward(); opt.step(); opt.zero_grad()
        if step % 500 == 0:
            print(f"  step {step:4d} | pred {L_pred.item():.3f} gate {L_gate.item():.3f}")

    # ---- STAGE 2: gates ----
    ballR, magR = _routing_argmax(gc, rd_hd, HD["z1"], presH)
    act = torch.zeros(HD["z1"].shape[0], dtype=torch.long, device=dev); vy = HD["vy"].cpu().numpy()
    with torch.no_grad():
        corr = torch.stack([gc.corr(HD["z1"][:, k], rd_hd[:, k]) for k in range(NSLOT)], 1)
        z1m = HD["z1"] + corr
        full = HD["z1"] + m.predictor(torch.stack([HD["z0"], z1m], 1), act, effector_slot=PADDLE_SLOT)
        # slot-reliance: zero slots, keep corr
        z1z = corr.clone()
        full0 = m.predictor(torch.stack([torch.zeros_like(HD["z0"]), z1z], 1), act, effector_slot=PADDLE_SLOT)
    pred_i = Rball(full[:, BALL_SLOT].cpu().numpy()); pred_0 = Rball(full0[:, BALL_SLOT].cpu().numpy())
    err_i = np.mean(np.linalg.norm(pred_i - nb_hd, axis=1)); err_0 = np.mean(np.linalg.norm(pred_0 - nb_hd, axis=1))
    reliance = err_0 / max(err_i, 1e-6)
    y0 = Rball(HD["z1"][:, BALL_SLOT].cpu().numpy())[:, 1]; vp = pred_i[:, 1] - y0
    rev = np.sign(vp) != np.sign(vy); pb = float(np.mean(rev[presH])); gh = float(np.mean(rev[~presH]))
    print("=" * 80)
    print(f"RUNG 3 — emergent field routing (shared coupling, NO BALL_SLOT, {int(presH.sum())} contact)")
    print(f"  ROUTING argmax-on-ball {100*ballR:.0f}% (bar ≥90%, was {100*ball0:.0f}% mis-routed)  per-slot " + " ".join(f"s{k}={magR[k]:.2f}" for k in range(NSLOT)) + f"  (ball={BALL_SLOT})")
    print(f"  NO-REGRESSION  present-bounce {pb:.2f} (≥0.88) · ghost {gh:.3f} (≤0.06) · slot-reliance {reliance:.1f}× (≥~33)")
    ok = ballR >= 0.90 and pb >= 0.88 and gh <= 0.06 and reliance >= 30
    print(f"  -> RUNG 3 {'DONE' if ok else 'NOT YET'}  ({'routing emerged' if ballR>=0.9 else 'mis-routes — Stage-3 triage (substrate / speed-σ)'})")
    print("=" * 80)
    np.savez("results/gen3_routing_gate.npz", argmax_ball=ballR, mag=magR, misroute0=ball0, mag0=mag0,
             pb=pb, gh=gh, reliance=reliance, ok=ok)


if __name__ == "__main__":
    import argparse
    a = argparse.ArgumentParser(); a.add_argument("--steps", type=int, default=2500); a.add_argument("--mask", action="store_true"); ar = a.parse_args()
    main(steps=ar.steps, mask=ar.mask)
