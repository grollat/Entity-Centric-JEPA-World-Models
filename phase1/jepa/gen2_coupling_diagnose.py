"""
GEN2 coupling DIAGNOSTIC pass — split the bundled failure (present-bounce 0.59 / paddle-misrouted /
mutable ~0) into its causes, so the fix is chosen not guessed. NO fix implemented here, NO banking.

  Probe A  routing vs enactment   — hard-route injection to the ball slot (eval + tiny retrain control)
  Probe B  read-dimensionality    — 32->k projection sweep (only if A says enactment-bound)
  Probe C  mutable target density  — sparse-change vs dense next-state supervision

  python -m jepa.gen2_coupling_diagnose
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.train import get_device
from jepa.phaseb import BALL_SLOT, PADDLE_SLOT
from jepa.g2b_brickfield import _load_frozen, STACK, BL, BW, BTOP, BH, ROWS, COLS
from jepa.data import load_records
from jepa.g2b_v21 import load_replays, build_cases
from jepa.g2b_v21_full import fit_y_readout
from jepa.g2b_precheck0 import geom_balance, materialize
from jepa.phaseb_rollout import fit_ball_readout
from jepa.residual_field import ResidualCoupling
from jepa.gen2_residual import _precompute_reads

STRIDE = 3
MARGIN, LAM = 2.0, 0.5


def _prep(dev, m, hd_cap=6000):
    reps = load_replays("data/records_sparse", sparse=True, limit=260); ntr = 200
    tr_c = build_cases(reps[:ntr], STRIDE); hd_c = build_cases(reps[ntr:], STRIDE); bal = geom_balance(tr_c)
    if len(hd_c) > hd_cap:
        hd_c = hd_c[np.linspace(0, len(hd_c) - 1, hd_cap).astype(int)]
    TR = materialize(tr_c[bal], reps[:ntr], m, dev, STRIDE); rd_tr, brk_tr = _precompute_reads(tr_c[bal], reps[:ntr], m, dev, STRIDE)
    HD = materialize(hd_c, reps[ntr:], m, dev, STRIDE); rd_hd, brk_hd = _precompute_reads(hd_c, reps[ntr:], m, dev, STRIDE)
    for k in TR: TR[k] = TR[k].to(dev)
    for k in HD: HD[k] = HD[k].to(dev)
    rd_tr = torch.from_numpy(rd_tr).float().to(dev); rd_hd = torch.from_numpy(rd_hd).float().to(dev)
    # Probe-C extras: ball-cell occupancy now/next + change density (true grids = yardstick)
    def occ_ballcell(cases, reps):
        now, nxt = [], []
        for c in cases:
            ep, t = int(c["ep"]), int(c["t"]); _f, s, g = reps[ep]
            g = g.reshape(g.shape[0], ROWS, COLS)
            bx, by = s[t]["ball"]["x"], s[t]["ball"]["y"]
            col = int(np.clip((bx - BL) / BW, 0, COLS - 1)); row = int(np.clip((by - BTOP) / BH, 0, ROWS - 1))
            now.append(g[t, row, col]); nxt.append(g[min(t + STRIDE, g.shape[0] - 1), row, col])
        return np.array(now), np.array(nxt)
    tr_now, tr_nxt = occ_ballcell(tr_c[bal], reps[:ntr]); hd_now, hd_nxt = occ_ballcell(hd_c, reps[ntr:])
    def occ_3x3(cases, reps):
        """3x3 TRUE-occupancy neighborhood around the ball's cell (geometry, like v2.1 local_read). (N,9)."""
        out = []
        for c in cases:
            ep, t = int(c["ep"]), int(c["t"]); _f, s, g = reps[ep]; g = g.reshape(g.shape[0], ROWS, COLS)
            bx, by = s[t]["ball"]["x"], s[t]["ball"]["y"]
            col = int(np.clip((bx - BL) / BW, 0, COLS - 1)); row = int(np.clip((by - BTOP) / BH, 0, ROWS - 1))
            patch = np.zeros(9, np.float32)
            for j, (dr, dc) in enumerate([(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]):
                r, cc = row + dr, col + dc
                if 0 <= r < ROWS and 0 <= cc < COLS:
                    patch[j] = g[t, r, cc]
            out.append(patch)
        return np.array(out, np.float32)
    occ3_tr = occ_3x3(tr_c[bal], reps[:ntr]); occ3_hd = occ_3x3(hd_c, reps[ntr:])
    chg = np.mean([np.mean(np.abs(reps[ei][2].reshape(-1, ROWS * COLS)[1:] - reps[ei][2].reshape(-1, ROWS * COLS)[:-1]) > 0.5) for ei in range(ntr, 260)])
    return dict(TR=TR, HD=HD, rd_tr=rd_tr, rd_hd=rd_hd, brk_tr=brk_tr, brk_hd=brk_hd,
                tr_now=tr_now, tr_nxt=tr_nxt, hd_now=hd_now, hd_nxt=hd_nxt, change_density=float(chg),
                occ3_tr=torch.from_numpy(occ3_tr).float().to(dev), occ3_hd=torch.from_numpy(occ3_hd).float().to(dev))


@torch.no_grad()
def _pbounce(inj, D, m, Rball, dev):
    """inj (N,5,d) -> present-bounce, ghost on held-out."""
    HD = D["HD"]; act = torch.zeros(HD["z1"].shape[0], dtype=torch.long, device=dev)
    full = HD["z1"] + m.predictor(torch.stack([HD["z0"], HD["z1"] + inj], 1), act, effector_slot=PADDLE_SLOT)
    y0 = Rball(HD["z1"][:, BALL_SLOT].cpu().numpy())[:, 1]; vp = Rball(full[:, BALL_SLOT].cpu().numpy())[:, 1] - y0
    vy = HD["vy"].cpu().numpy(); pres = HD["present"].cpu().numpy() > 0.5
    rev = np.sign(vp) != np.sign(vy)
    return float(np.mean(rev[pres])), float(np.mean(rev[~pres]))


def _train_coupling(D, m, yread, dev, d, hard_route=False, kproj=None, steps=1500):
    """tiny control coupling: optional ball-only hard-routing, optional 32->k bottleneck."""
    rc = ResidualCoupling(d).to(dev)
    proj = nn.Linear(32, kproj).to(dev) if kproj else None
    inj_in = (nn.Sequential(proj, nn.ReLU(), nn.Linear(kproj, 64), nn.ReLU(), nn.Linear(64, d)).to(dev)
              if kproj else rc.inj)
    if kproj:
        nn.init.zeros_(inj_in[-1].weight); nn.init.zeros_(inj_in[-1].bias)
    params = list(inj_in.parameters())
    opt = torch.optim.Adam(params, lr=1e-3)
    TR = D["TR"]; rd_tr = D["rd_tr"]; sig = (TR["z2"] - TR["z1"]).std().clamp_min(1e-3); n = TR["z1"].shape[0]
    for step in range(steps):
        bi = torch.randint(0, n, (256,), device=dev); act = torch.zeros(256, dtype=torch.long, device=dev)
        inj_all = inj_in(rd_tr[bi])                                   # (256,5,d)
        inj = torch.zeros_like(inj_all)
        if hard_route:
            inj[:, BALL_SLOT] = inj_all[:, BALL_SLOT]
        else:
            inj = inj_all
        full = TR["z1"][bi] + m.predictor(torch.stack([TR["z0"][bi], TR["z1"][bi] + inj], 1), act, effector_slot=PADDLE_SLOT)
        L_pred = (((full - TR["z2"][bi]) / sig) ** 2).mean()
        pred = full[:, BALL_SLOT]; dy = yread(pred) - yread(TR["z1"][bi][:, BALL_SLOT]); rev = -dy * torch.sign(TR["vy"][bi])
        pres = TR["present"][bi]; L_gate = (pres * F.relu(MARGIN - rev) + (1 - pres) * F.relu(MARGIN + rev)).mean()
        (L_pred + LAM * L_gate).backward(); opt.step(); opt.zero_grad()
    @torch.no_grad()
    def inj_fn(reads):
        a = inj_in(reads); o = torch.zeros_like(a)
        if hard_route:
            o[:, BALL_SLOT] = a[:, BALL_SLOT]; return o
        return a
    return inj_fn


def main():
    dev = get_device(); m, cfg = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev); d = cfg["d_slot"]
    yread = fit_y_readout(m, dev, STRIDE); Rball = fit_ball_readout(m, load_records("data/records,data/records_rand", 20), dev, STRIDE)
    print("prep…"); D = _prep(dev, m)
    rc = ResidualCoupling(d).to(dev); rc.load_state_dict(torch.load("jepa/gen2_coupling.pt", map_location=dev)["rc"]); rc.eval()
    rd_hd = D["rd_hd"]

    # ---- PROBE A — routing vs enactment ----
    with torch.no_grad():
        inj_all = rc.inj(rd_hd)
        inj_hard = torch.zeros_like(inj_all); inj_hard[:, BALL_SLOT] = inj_all[:, BALL_SLOT]
    pb_all, gh_all = _pbounce(inj_all, D, m, Rball, dev)
    pb_evalhard, gh_evalhard = _pbounce(inj_hard, D, m, Rball, dev)
    inj_fn_rt = _train_coupling(D, m, yread, dev, d, hard_route=True)        # fair control: retrain ball-only
    pb_rt, gh_rt = _pbounce(inj_fn_rt(rd_hd), D, m, Rball, dev)
    routing_bound = pb_rt >= 0.73 and pb_rt - pb_all > 0.1
    enact_bound = pb_rt < 0.73

    # ---- PROBE C — mutable target density (independent) ----
    def ridge_r2(Xtr, Ytr, Xte, Yte):
        mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd < 1e-6] = 1
        R = Ridge(1.0).fit((Xtr - mu) / sd, Ytr); P = R.predict((Xte - mu) / sd)
        return r2_score(Yte, P)
    rdt = D["rd_tr"][:, 0].cpu().numpy(); rdh = rd_hd[:, 0].cpu().numpy()
    bt = D["brk_tr"]; bh = D["brk_hd"]; presT = D["TR"]["present"].cpu().numpy() > 0.5; presH = D["HD"]["present"].cpu().numpy() > 0.5
    r2_sparse = ridge_r2(rdt[presT], bt[presT], rdh[presH], bh[presH]) if presT.sum() > 5 else float("nan")
    r2_dense = ridge_r2(rdt, bt, rdh[presH], bh[presH])                      # trained on ALL cases (dense)

    # ---- PROBE B — dim sweep + the DECISIVE hand-occupancy control ----
    bcurve = {}
    for kp in [1, 2, 4, 8, None]:
        fn = _train_coupling(D, m, yread, dev, d, hard_route=True, kproj=kp)
        pbk, _ = _pbounce(fn(rd_hd), D, m, Rball, dev); bcurve[kp if kp else 32] = pbk
    # HAND clean reads (ball-only) — isolates read-content & GEOMETRY from the mechanism:
    #   scalar present-flag (no geometry)  vs  3x3 true-occupancy neighborhood (v2.1-style geometry).
    def _clean_control(tr_in, hd_in):
        inj_c = nn.Sequential(nn.Linear(tr_in.shape[1], 64), nn.ReLU(), nn.Linear(64, d)).to(dev)
        nn.init.zeros_(inj_c[-1].weight); nn.init.zeros_(inj_c[-1].bias)
        opt = torch.optim.Adam(inj_c.parameters(), 1e-3)
        TR = D["TR"]; sig = (TR["z2"] - TR["z1"]).std().clamp_min(1e-3); n = TR["z1"].shape[0]
        for step in range(1500):
            bi = torch.randint(0, n, (256,), device=dev); act = torch.zeros(256, dtype=torch.long, device=dev)
            a = inj_c(tr_in[bi]); inj = torch.zeros(256, 5, d, device=dev); inj[:, BALL_SLOT] = a
            full = TR["z1"][bi] + m.predictor(torch.stack([TR["z0"][bi], TR["z1"][bi] + inj], 1), act, effector_slot=PADDLE_SLOT)
            L_pred = (((full - TR["z2"][bi]) / sig) ** 2).mean()
            pred = full[:, BALL_SLOT]; dy = yread(pred) - yread(TR["z1"][bi][:, BALL_SLOT]); rev = -dy * torch.sign(TR["vy"][bi])
            pres = TR["present"][bi]; L_gate = (pres * F.relu(MARGIN - rev) + (1 - pres) * F.relu(MARGIN + rev)).mean()
            (L_pred + LAM * L_gate).backward(); opt.step(); opt.zero_grad()
        with torch.no_grad():
            ah = inj_c(hd_in); injh = torch.zeros(hd_in.shape[0], 5, d, device=dev); injh[:, BALL_SLOT] = ah
        return _pbounce(injh, D, m, Rball, dev)[0]
    pb_hand = _clean_control(D["TR"]["present"][:, None], D["HD"]["present"][:, None])      # scalar (no geometry)
    pb_hand3 = _clean_control(D["occ3_tr"], D["occ3_hd"])                                   # 3x3 (geometry)

    print("=" * 74)
    print("GEN2 COUPLING DIAGNOSTIC")
    print("-" * 74)
    print(f"PROBE A (routing vs enactment), present-bounce on held-out (bar ~0.75):")
    print(f"   learned all-slot {pb_all:.2f} | eval hard-route {pb_evalhard:.2f} | RETRAIN hard-route(ball-only) {pb_rt:.2f}")
    verdict = "ROUTING-BOUND" if routing_bound else ("ENACTMENT-BOUND" if enact_bound else "BOTH / unclear")
    print(f"   -> {verdict}")
    print(f"PROBE C (mutable target density): cells changing/step {100*D['change_density']:.2f}%")
    print(f"   break-loc R² — SPARSE (present-only train) {r2_sparse:.2f} | DENSE (all-case train) {r2_dense:.2f}")
    print(f"PROBE B (hard-routed ball-only) present-bounce vs k: " + " ".join(f"k{kk}={vv:.2f}" for kk, vv in bcurve.items()))
    print(f"   HAND clean read -> SCALAR present-flag {pb_hand:.2f}  |  3x3 occ-neighborhood (geometry) {pb_hand3:.2f}   (v2.1 hand-grid ref 0.79)")
    print("-" * 74)
    geom_bound = pb_hand3 >= 0.75 and pb_hand3 - pb_hand > 0.08      # geometry (3x3) clears, scalar doesn't
    if geom_bound:
        fix = "READ A NEIGHBORHOOD not a point: the bounce needs the 3x3 residual geometry (which side the brick is on); single-point read loses direction. Grid-free continuous 3x3 residual read (no scaffold)."
    elif pb_hand3 >= 0.75:
        fix = "occupancy-readout off the residual (read content is the gap) — NOTED scaffold"
    else:
        fix = "DEEPER: even a perfect 3x3 occupancy read caps ~%.2f in this harness -> mechanism/where-to-read or a harness-vs-v2.1 metric gap; escalate before assuming a coupling wall" % pb_hand3
    print(f"VERDICT: {verdict}.")
    print(f"  Bounce fix (NOT implemented this pass): {fix}")
    print(f"  PROBE C is CONFOUNDED (break-loc regresses the read's own position; a feature vector can't) -> INCONCLUSIVE.")
    print(f"     proper mutable test = an occ-head writeability probe (v2.1-style next-occ), not built this pass.")
    print("=" * 74)
    np.savez("results/gen2_probeA_routing.npz", pb_all=pb_all, pb_evalhard=pb_evalhard, pb_rt=pb_rt, verdict=verdict)
    np.savez("results/gen2_probeC_targetdensity.npz", change_density=D["change_density"], r2_sparse=r2_sparse, r2_dense=r2_dense)
    if bcurve:
        np.savez("results/gen2_probeB_dimsweep.npz", curve=bcurve)


if __name__ == "__main__":
    main()
