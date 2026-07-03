"""
RUNG 3 fix — FIELD-GATED coupling so routing EMERGES (no BALL_SLOT pin).

Naive shared coupling f(z_k, read_k) mis-routes to the paddle because nothing forces 'empty read → no
interaction': the paddle slot emits a correction driven by its own content z_paddle even over empty space.
Fix: make the coupling identically zero on an empty field read, by construction —

    SUBTRACTIVE EMPTY-BASELINE:   corr_k = f(z_k, read_k) − f(z_k, ∅)

so a slot over empty space contributes nothing (∅−∅=0) and only a slot reading real brick structure (the
ball entering the field) corrects. Routing emerges from WHERE the field structure is. This is the present-
vs-empty counterfactual the ghost gate already measures — gate(0)=0 is a game-agnostic inductive bias
('no field → no field interaction'), names no slot, no region, no constant.

ONE shared f over all slots (never per-slot). Gates identical to rung-3.

  python -m jepa.gen3_gated_coupling
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.train import get_device
from jepa.phaseb import BALL_SLOT, PADDLE_SLOT
from jepa.g2b_brickfield import _load_frozen
from jepa.data import load_records
from jepa.g2b_v21 import load_replays, build_cases
from jepa.g2b_v21_full import fit_y_readout
from jepa.g2b_precheck0 import geom_balance, materialize
from jepa.phaseb_rollout import fit_ball_readout
from jepa.gen2_geometric_read import GeomCoupling
from jepa.gen3_routing import _precompute, NSLOT, STRIDE, MARGIN, LAM


def gated_corr(gc, z_k, read_k):
    """f(z,read) − f(z,∅): identically 0 when read_k is the empty (zero) field read."""
    return gc.corr(z_k, read_k) - gc.corr(z_k, torch.zeros_like(read_k))


def _routing(gc, reads, z1, pres):
    with torch.no_grad():
        corr = torch.stack([gated_corr(gc, z1[:, k], reads[:, k]) for k in range(NSLOT)], 1)
    mag = corr.norm(dim=-1).cpu().numpy()
    return float(np.mean(mag[pres].argmax(1) == BALL_SLOT)), mag[pres].mean(0)


def main(steps=2500, hd_cap=6000, mask=False):
    dev = get_device(); m, cfg = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev); d = cfg["d_slot"]
    yread = fit_y_readout(m, dev, STRIDE); Rball = fit_ball_readout(m, load_records("data/records,data/records_rand", 20), dev, STRIDE)
    reps = load_replays("data/records_sparse", sparse=True, limit=260); ntr = 200
    tr_c = build_cases(reps[:ntr], STRIDE); hd_c = build_cases(reps[ntr:], STRIDE); bal = geom_balance(tr_c)
    if len(hd_c) > hd_cap:
        hd_c = hd_c[np.linspace(0, len(hd_c) - 1, hd_cap).astype(int)]
    print(f"rung3-gated: {len(bal)} train, {len(hd_c)} held-out (field={'masked' if mask else 'full-scene'})")
    TR = materialize(tr_c[bal], reps[:ntr], m, dev, STRIDE); HD = materialize(hd_c, reps[ntr:], m, dev, STRIDE)
    for k in TR: TR[k] = TR[k].to(dev)
    for k in HD: HD[k] = HD[k].to(dev)
    rd_tr, _ = _precompute(tr_c[bal], reps[:ntr], m, dev, STRIDE, mask=mask)
    rd_hd, nb_hd = _precompute(hd_c, reps[ntr:], m, dev, STRIDE, mask=mask)
    rd_tr = torch.from_numpy(rd_tr).float().to(dev); rd_hd = torch.from_numpy(rd_hd).float().to(dev)
    presT = TR["present"]; presH = HD["present"].cpu().numpy() > 0.5

    gc = GeomCoupling(d).to(dev); opt = torch.optim.Adam(gc.parameters(), lr=1e-3)
    sig = (TR["z2"] - TR["z1"]).std().clamp_min(1e-3); n = TR["z1"].shape[0]

    # ---- STAGE 0: gate-property sanity (corr on the ZERO read must be ~0, by construction) ----
    with torch.no_grad():
        zr = torch.zeros_like(rd_hd[:50, 0])
        c0 = gated_corr(gc, HD["z1"][:50, PADDLE_SLOT], zr).norm(dim=-1).mean().item()
    print(f"STAGE 0  gate sanity: ‖corr‖ on EMPTY read = {c0:.2e}  ({'ZERO by construction ✓' if c0 < 1e-4 else 'NOT zero ✗'})")
    np.savez("results/gen3_gate_sanity.npz", empty_corr=c0)

    # ---- STAGE 1: train the gated shared coupling ----
    for step in range(steps):
        bi = torch.randint(0, n, (256,), device=dev); act = torch.zeros(256, dtype=torch.long, device=dev)
        corr = torch.stack([gated_corr(gc, TR["z1"][bi][:, k], rd_tr[bi][:, k]) for k in range(NSLOT)], 1)
        z1m = TR["z1"][bi] + corr
        full = TR["z1"][bi] + m.predictor(torch.stack([TR["z0"][bi], z1m], 1), act, effector_slot=PADDLE_SLOT)
        L_pred = (((full - TR["z2"][bi]) / sig) ** 2).mean()
        pred = full[:, BALL_SLOT]; dy = yread(pred) - yread(TR["z1"][bi][:, BALL_SLOT]); rev = -dy * torch.sign(TR["vy"][bi]); pres = presT[bi]
        L_gate = (pres * F.relu(MARGIN - rev) + (1 - pres) * F.relu(MARGIN + rev)).mean()
        (L_pred + LAM * L_gate).backward(); opt.step(); opt.zero_grad()
        if step % 500 == 0:
            print(f"  step {step:4d} | pred {L_pred.item():.3f} gate {L_gate.item():.3f}")

    # ---- STAGE 2: gates ----
    ballR, magR = _routing(gc, rd_hd, HD["z1"], presH)
    act = torch.zeros(HD["z1"].shape[0], dtype=torch.long, device=dev); vy = HD["vy"].cpu().numpy()
    with torch.no_grad():
        corr = torch.stack([gated_corr(gc, HD["z1"][:, k], rd_hd[:, k]) for k in range(NSLOT)], 1)
        # FUNCTIONAL routing: how much does EACH slot's correction change the prediction (norm is
        # confounded by feature brightness — the paddle is bright but its corr may be inert).
        base = m.predictor(torch.stack([HD["z0"], HD["z1"]], 1), act, effector_slot=PADDLE_SLOT)
        eff = np.zeros((HD["z1"].shape[0], NSLOT))
        for k in range(NSLOT):
            ck = torch.zeros_like(corr); ck[:, k] = corr[:, k]
            pk = m.predictor(torch.stack([HD["z0"], HD["z1"] + ck], 1), act, effector_slot=PADDLE_SLOT)
            eff[:, k] = (pk - base).norm(dim=-1).sum(-1).cpu().numpy()
        ball_eff = float(np.mean(eff[presH].argmax(1) == BALL_SLOT)); eff_mean = eff[presH].mean(0)
        full = HD["z1"] + m.predictor(torch.stack([HD["z0"], HD["z1"] + corr], 1), act, effector_slot=PADDLE_SLOT)
        full0 = m.predictor(torch.stack([torch.zeros_like(HD["z0"]), corr.clone()], 1), act, effector_slot=PADDLE_SLOT)
    pred_i = Rball(full[:, BALL_SLOT].cpu().numpy()); pred_0 = Rball(full0[:, BALL_SLOT].cpu().numpy())
    err_i = np.mean(np.linalg.norm(pred_i - nb_hd, axis=1)); err_0 = np.mean(np.linalg.norm(pred_0 - nb_hd, axis=1))
    reliance = err_0 / max(err_i, 1e-6)
    y0 = Rball(HD["z1"][:, BALL_SLOT].cpu().numpy())[:, 1]; vp = pred_i[:, 1] - y0
    rev = np.sign(vp) != np.sign(vy); pb = float(np.mean(rev[presH])); gh = float(np.mean(rev[~presH]))
    print("=" * 80)
    print(f"RUNG 3 GATED — emergent routing (subtractive gate, {int(presH.sum())} contact, field={'masked' if mask else 'full'})")
    print(f"  ROUTING (‖corr‖)     argmax-on-ball {100*ballR:.0f}%   per-slot " + " ".join(f"s{k}={magR[k]:.2f}" for k in range(NSLOT)))
    print(f"  ROUTING (functional) argmax-on-ball {100*ball_eff:.0f}% (bar ≥90%)   per-slot Δpred " + " ".join(f"s{k}={eff_mean[k]:.2f}" for k in range(NSLOT)) + f"  (ball={BALL_SLOT})")
    print(f"  NO-REGRESSION  present-bounce {pb:.2f} (≥0.88) · ghost {gh:.3f} (≤0.06) · slot-reliance {reliance:.1f}× (≥~33)")
    ok = ball_eff >= 0.90 and pb >= 0.88 and gh <= 0.06 and reliance >= 30      # functional routing is the real gate
    print(f"  -> RUNG 3 {'DONE — routing emerged, no BALL_SLOT' if ok else 'NOT YET'}")
    print("=" * 80)
    np.savez("results/gen3_routing_gate.npz", argmax_ball=ballR, mag=magR, pb=pb, gh=gh, reliance=reliance, ok=ok, masked=mask)


if __name__ == "__main__":
    import argparse
    a = argparse.ArgumentParser(); a.add_argument("--steps", type=int, default=2500); a.add_argument("--mask", action="store_true")
    ar = a.parse_args(); main(steps=ar.steps, mask=ar.mask)
