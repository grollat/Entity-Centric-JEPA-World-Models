"""
GEN2 (rung 2) — the field as the RESIDUAL SCENE (no grid, no brick assumption).

field := the dense spatial residual of the frozen encoder feature map after the entity slots are
explained away. Self-supervised by construction (subtraction/masking, not a label). True grid is used
ONLY as an eval yardstick inside the gate functions (like every BFO probe) — never in the model.

STAGE 0 = the dissociation gate (linear probes only, no coupling training). Gates everything.

  python -m jepa.gen2_residual --stage 0
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.train import get_device
from jepa.g2b_brickfield import _load_frozen, STACK, BL, BW, BTOP, BH, ROWS, COLS
from jepa.data import load_records, _replay_single_frames
from jepa.transporter_seed import TransporterSeed
from jepa.gen1c_foldin import _seed_for

W, H, STRIDE = 200.0, 240.0, 3
CELL_XY = np.array([[BL + (c + 0.5) * BW, BTOP + (r + 0.5) * BH] for r in range(ROWS) for c in range(COLS)], np.float32)
CELL_NORM = np.stack([CELL_XY[:, 0] / W * 2 - 1, CELL_XY[:, 1] / H * 2 - 1], -1)   # (48,2)


def _sample(feat, norm_xy):
    """grid_sample feat (1,C,h,w) at norm coords (N,2) in [-1,1] -> (N,C)."""
    g = torch.from_numpy(norm_xy.astype(np.float32))[None, :, None, :].to(feat.device)   # (1,N,1,2)
    return F.grid_sample(feat, g, align_corners=False, padding_mode="zeros")[0, :, :, 0].T  # (N,C)


def _mask_entities(early, kp_norm, rad=1):
    """variant (M): zero conv1 feature neighborhoods around the ball+paddle keypoints. (1,C,h,w)."""
    res = early.clone(); _, _, h, w = early.shape
    for nx, ny in kp_norm:
        gx = int(round((nx + 1) / 2 * (w - 1))); gy = int(round((ny + 1) / 2 * (h - 1)))
        res[:, :, max(0, gy - rad):gy + rad + 1, max(0, gx - rad):gx + rad + 1] = 0.0
    return res


@torch.no_grad()
def stage0(records_dir="data/records_rand", n_eps=40, variant="M"):
    dev = get_device()
    m, cfg = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev)
    ts = TransporterSeed(dev)
    # collectors: cell-level (occupancy) + frame-level (entity decode) + energy map
    Xr_cell, Xf_cell, occ, grp_cell = [], [], [], []
    Xr_fr, Xf_fr, ball_fr, pad_fr, grp_fr = [], [], [], [], []
    energy = np.zeros((20, 20), np.float64); ecount = 0
    for ei, rec in enumerate(load_records(records_dir, n_eps)):
        f, s = _replay_single_frames(rec); fr = f.astype(np.float32) / 255.0
        seed = _seed_for(ts, fr, np.array(rec.actions), "B")
        for t in range(STACK * STRIDE, len(s) - 1, STRIDE):
            if not s[t]["launched"] or t >= len(fr):
                continue
            idx = [max(0, t - (STACK - 1 - k) * STRIDE) for k in range(STACK)]
            obs = torch.from_numpy(fr[idx])[None].to(dev)
            early, _ = m.cnn.forward_maps(obs)                       # (1,32,20,20) full features
            res = _mask_entities(early, seed[t])                     # residual (entities removed)
            # cell-level present-vs-empty (eval label = true occupancy at that cell)
            rc = _sample(res, CELL_NORM).cpu().numpy(); fc = _sample(early, CELL_NORM).cpu().numpy()
            grid = np.asarray(s[t]["bricks"], np.float32).reshape(-1)   # (48,) EVAL yardstick
            Xr_cell.append(rc); Xf_cell.append(fc); occ.append(grid); grp_cell.append(np.full(48, ei))
            # frame-level entity decode (avg-pool, position-preserving). NB: a linear probe can't decode a
            # POINT's (x,y) from a pooled map (ball ~2px -> argmax-like); the paddle (extended) is the clean
            # entity-removal signal, corroborated by the residual energy map.
            pr = F.avg_pool2d(res, 2).reshape(-1).cpu().numpy(); pf = F.avg_pool2d(early, 2).reshape(-1).cpu().numpy()
            Xr_fr.append(pr); Xf_fr.append(pf)
            ball_fr.append([s[t]["ball"]["x"], s[t]["ball"]["y"]]); pad_fr.append(s[t]["paddle"]["x"]); grp_fr.append(ei)
            energy += (res[0] ** 2).sum(0).cpu().numpy(); ecount += 1
    Xr_cell = np.concatenate(Xr_cell); Xf_cell = np.concatenate(Xf_cell); occ = np.concatenate(occ); grp_cell = np.concatenate(grp_cell)
    Xr_fr = np.array(Xr_fr); Xf_fr = np.array(Xf_fr); ball_fr = np.array(ball_fr); pad_fr = np.array(pad_fr); grp_fr = np.array(grp_fr)

    def bacc(X, y, g):
        X = np.nan_to_num(X); tr, te = next(GroupShuffleSplit(1, test_size=0.3, random_state=0).split(X, groups=g))
        mu, sd = X[tr].mean(0), X[tr].std(0); sd[sd < 1e-6] = 1
        clf = LogisticRegression(max_iter=400, class_weight="balanced").fit((X[tr] - mu) / sd, y[tr])
        return balanced_accuracy_score(y[te], clf.predict((X[te] - mu) / sd))

    def r2(X, Y, g):
        X = np.nan_to_num(X); Y = np.asarray(Y, np.float32)
        if Y.ndim == 1:
            Y = Y[:, None]
        tr, te = next(GroupShuffleSplit(1, test_size=0.3, random_state=0).split(X, groups=g))
        mu, sd = X[tr].mean(0), X[tr].std(0); sd[sd < 1e-6] = 1
        R = Ridge(1.0).fit((X[tr] - mu) / sd, Y[tr])
        P = np.atleast_2d(R.predict((X[te] - mu) / sd)); P = P if P.shape[0] == len(te) else P.T
        return max(0.0, float(np.mean([r2_score(Y[te, d], P[:, d]) for d in range(Y.shape[1])])))

    occ_b = (occ > 0.5).astype(int)
    res_occ = bacc(Xr_cell, occ_b, grp_cell)        # bricks survive in residual?
    full_occ = bacc(Xf_cell, occ_b, grp_cell)       # ceiling
    res_ball = r2(Xr_fr, ball_fr, grp_fr); full_ball = r2(Xf_fr, ball_fr, grp_fr)
    res_pad = r2(Xr_fr, pad_fr.astype(np.float32), grp_fr); full_pad = r2(Xf_fr, pad_fr.astype(np.float32), grp_fr)

    # energy map PNG
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.figure(figsize=(3.2, 3.4)); plt.imshow(energy / max(ecount, 1), cmap="magma"); plt.colorbar(fraction=0.046)
    plt.title("residual feature energy (20×20)\nhigh=brick region, low=entities", fontsize=8); plt.xticks([]); plt.yticks([])
    plt.tight_layout(); plt.savefig("results/gen2_stage0_energy.png", dpi=110); plt.close()

    brick_ok = res_occ >= 0.75
    # entity-removal: the paddle (linearly decodable) must drop to <=half; the ball is removed by
    # construction (masked) and its linear position-decode is degenerate for full too (probe limit).
    ent_removed = full_pad > 0.3 and res_pad <= 0.5 * full_pad
    print("=" * 72)
    print(f"GEN2 STAGE 0 — dissociation gate (variant {variant}, {len(occ)} cell-samples, {len(Xr_fr)} frames)")
    print(f"  BRICKS SURVIVE   residual present-vs-empty bal-acc {res_occ:.3f}  (full {full_occ:.3f} · slot-floor 0.56 · bar ≥0.75)  {'✓' if brick_ok else '✗'}")
    print(f"  ENTITIES REMOVED paddle R² {res_pad:.2f} → vs full {full_pad:.2f}  (bar ≤½full)  {'✓' if ent_removed else '✗'}   [ball masked by construction; linear pos-decode degenerate: res {res_ball:.2f}/full {full_ball:.2f}]")
    verdict = "PASS" if (brick_ok and ent_removed) else ("PARTIAL" if brick_ok else "FAIL")
    print(f"  -> {verdict}  ({'proceed to Stage 1' if verdict=='PASS' else 'STOP — do NOT add the hand grid back' if verdict=='FAIL' else 'support-mask needed; carry minimal delineation'})")
    print(f"  energy map -> results/gen2_stage0_energy.png")
    print("=" * 72)
    np.savez("results/gen2_stage0_dissociation.npz", res_occ=res_occ, full_occ=full_occ,
             res_ball=res_ball, full_ball=full_ball, res_pad=res_pad, full_pad=full_pad, variant=variant, verdict=verdict)
    return verdict


def _synth_frame(cand_xy, on, bx, by, px):
    """84x84 grayscale: off-lattice gray blobs (val 120) + paddle (200, bottom) + ball (255). Matches
    Breakout intensities so the frozen conv1 sees familiar features. sim coords -> 84px."""
    f = np.zeros((84, 84), np.float32)
    sx, sy = 84 / W, 84 / H
    for (x, y), o in zip(cand_xy, on):
        if o:
            cx, cy = int(x * sx), int(y * sy)
            f[max(0, cy - 2):cy + 2, max(0, cx - 5):cx + 5] = 120          # ~10x4 brick-like blob
    pcx, pcy = int(px * sx), int(220 * sy)
    f[pcy - 1:pcy + 2, max(0, pcx - 6):pcx + 6] = 200                       # paddle bar
    bcx, bcy = int(bx * sx), int(by * sy)
    f[max(0, bcy - 1):bcy + 1, max(0, bcx - 1):bcx + 1] = 255              # ball
    return f


@torch.no_grad()
def generalization_check(n_boards=60, n_cand=24, mode="scatter"):
    """The real test: scatter the static structure OFF the 6x8 lattice and require the SAME residual
    construction to pass bricks-survive. If it only works on-grid, we re-fit gridness."""
    dev = get_device()
    m, cfg = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev)
    rng = np.random.default_rng(0)
    # fixed OFF-lattice candidate positions (random scatter / lanes), demonstrably not the 6x8 centers
    if mode == "lanes":
        ys = rng.uniform(35, 150, n_cand); xs = rng.choice(np.linspace(20, 180, 5), n_cand) + rng.uniform(-6, 6, n_cand)
    else:
        xs = rng.uniform(15, 185, n_cand); ys = rng.uniform(35, 150, n_cand)
    cand = np.stack([xs, ys], -1).astype(np.float32)
    cand_norm = np.stack([cand[:, 0] / W * 2 - 1, cand[:, 1] / H * 2 - 1], -1)
    Xr, occ, grp = [], [], []
    for bd in range(n_boards):
        on = rng.random(n_cand) < 0.5
        px = rng.uniform(30, 170); bx0, by0 = rng.uniform(20, 180), rng.uniform(150, 200)
        vx, vy = rng.uniform(-3, 3), rng.uniform(-3, 3)
        stack = [_synth_frame(cand, on, bx0 + vx * k, by0 + vy * k, px) for k in range(STACK)]
        obs = torch.from_numpy(np.stack(stack) / 255.0)[None].float().to(dev)
        early, _ = m.cnn.forward_maps(obs)
        ball_n = [( (bx0 + vx * (STACK - 1)) / W * 2 - 1, (by0 + vy * (STACK - 1)) / H * 2 - 1)]
        pad_n = [(px / W * 2 - 1, 220 / H * 2 - 1)]
        res = _mask_entities(early, np.array(ball_n + pad_n))
        Xr.append(_sample(res, cand_norm).cpu().numpy()); occ.append(on.astype(int)); grp.append(np.full(n_cand, bd))
    Xr = np.concatenate(Xr); occ = np.concatenate(occ); grp = np.concatenate(grp)
    tr, te = next(GroupShuffleSplit(1, test_size=0.3, random_state=0).split(Xr, groups=grp))
    Xr = np.nan_to_num(Xr); mu, sd = Xr[tr].mean(0), Xr[tr].std(0); sd[sd < 1e-6] = 1
    clf = LogisticRegression(max_iter=400, class_weight="balanced").fit((Xr[tr] - mu) / sd, occ[tr])
    ba = balanced_accuracy_score(occ[te], clf.predict((Xr[te] - mu) / sd))
    ok = ba >= 0.75
    # confirm OFF-lattice: min distance from candidates to the 6x8 cell centers
    dmin = np.min([np.linalg.norm(CELL_XY - c, axis=1).min() for c in cand])
    print("=" * 72)
    print(f"GEN2 — NON-GRID generalization check ({mode}, {n_boards} boards × {n_cand} off-lattice blobs)")
    print(f"  blobs are OFF the 6×8 lattice (min dist to any cell center {dmin:.0f}px, cell ~23×10px)")
    print(f"  residual present-vs-empty bal-acc {ba:.3f}  (on-grid was 0.998 · bar ≥0.75)  -> {'PASS — gridness removed' if ok else 'FAIL — Breakout-shaped'}")
    print("=" * 72)
    np.savez("results/gen2_nongrid.npz", bal_acc=ba, mode=mode, dmin=dmin, ok=ok)
    return ba, ok


@torch.no_grad()
def _precompute_reads(cases, reps, m, dev, stride, bs=64):
    """residual reads at the 5 slot positions (N,5,32) + break location (N,2). Residual masked at the
    TRUE entity positions (Stage-3 swaps to pixels). No full residual carried (one-step gates)."""
    from jepa.residual_field import mask_residual, STATIC_POS
    reads, brk = [], []
    obs_b, bn_b, pn_b, bnp_b, pnp_b, brk_b = [], [], [], [], [], []
    def flush():
        if not obs_b:
            return
        obs = torch.from_numpy(np.stack(obs_b)).to(dev)
        early, _ = m.cnn.forward_maps(obs)
        bn = torch.from_numpy(np.stack(bn_b).astype(np.float32)).to(dev)
        pn = torch.from_numpy(np.stack(pn_b).astype(np.float32)).to(dev)
        bnp = torch.from_numpy(np.stack(bnp_b).astype(np.float32)).to(dev)
        pnp = torch.from_numpy(np.stack(pnp_b).astype(np.float32)).to(dev)
        ent = torch.stack([bn, pn], 1)
        res = mask_residual(early, ent)                            # mask at the entity positions
        # VELOCITY-ANCHORED read: read AHEAD (extrapolate one stride) — the approaching brick, outside the mask
        read_ball = (2 * bn - bnp).clamp(-1, 1); read_pad = (2 * pn - pnp).clamp(-1, 1)
        sp = torch.cat([read_ball[:, None], read_pad[:, None], STATIC_POS.to(dev)[None].expand(len(obs_b), -1, -1)], 1)
        g = sp[:, :, None, :]
        r = F.grid_sample(res, g, align_corners=False, padding_mode="zeros")[..., 0].permute(0, 2, 1)
        reads.append(r.cpu().numpy()); brk.extend(brk_b)
        obs_b.clear(); bn_b.clear(); pn_b.clear(); bnp_b.clear(); pnp_b.clear(); brk_b.clear()
    from jepa.g2b_brickfield import BL, BW, BTOP, BH, COLS
    for c in cases:
        ep, t = int(c["ep"]), int(c["t"]); f, s, _g = reps[ep]
        idx = [max(0, t - (STACK - 1 - k) * stride) for k in range(STACK)]
        obs_b.append(f[idx].astype(np.float32) / 255.0)
        tp = max(0, t - stride)
        bx, by, px = s[t]["ball"]["x"], s[t]["ball"]["y"], s[t]["paddle"]["x"]
        bxp, byp, pxp = s[tp]["ball"]["x"], s[tp]["ball"]["y"], s[tp]["paddle"]["x"]
        bn_b.append([bx / W * 2 - 1, by / H * 2 - 1]); pn_b.append([px / W * 2 - 1, 220 / H * 2 - 1])
        bnp_b.append([bxp / W * 2 - 1, byp / H * 2 - 1]); pnp_b.append([pxp / W * 2 - 1, 220 / H * 2 - 1])
        names = c.dtype.names if hasattr(c, "dtype") else ()
        r = int(c["row"]) if names and "row" in names else 0
        cc = int(c["col"]) if names and "col" in names else 0
        brk_b.append([BL + (cc + 0.5) * BW, BTOP + (r + 0.5) * BH])     # broken-brick center (present cases)
        if len(obs_b) >= bs:
            flush()
    flush()
    return np.concatenate(reads), np.array(brk, np.float32)


def stage2(steps=2500, hd_cap=6000):
    from jepa.residual_field import ResidualCoupling
    from jepa.g2b_v21_full import fit_y_readout
    from jepa.g2b_v21 import load_replays, build_cases
    from jepa.g2b_precheck0 import geom_balance, materialize
    from jepa.phaseb_rollout import fit_ball_readout
    from jepa.phaseb import BALL_SLOT, PADDLE_SLOT
    MARGIN, LAM = 2.0, 0.5
    dev = get_device()
    m, cfg = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev)
    yread = fit_y_readout(m, dev, STRIDE)
    reps = load_replays("data/records_sparse", sparse=True, limit=260); ntr = 200
    tr_c = build_cases(reps[:ntr], STRIDE); hd_c = build_cases(reps[ntr:], STRIDE); bal = geom_balance(tr_c)
    if len(hd_c) > hd_cap:
        hd_c = hd_c[np.linspace(0, len(hd_c) - 1, hd_cap).astype(int)]   # keep structured-array dtype
    print(f"stage2: {len(bal)} train cases, {len(hd_c)} held-out")
    TR = materialize(tr_c[bal], reps[:ntr], m, dev, STRIDE); rd_tr, brk_tr = _precompute_reads(tr_c[bal], reps[:ntr], m, dev, STRIDE)
    HD = materialize(hd_c, reps[ntr:], m, dev, STRIDE); rd_hd, brk_hd = _precompute_reads(hd_c, reps[ntr:], m, dev, STRIDE)
    for k in TR: TR[k] = TR[k].to(dev)
    for k in HD: HD[k] = HD[k].to(dev)
    rd_tr = torch.from_numpy(rd_tr).float().to(dev); brk_tr = torch.from_numpy(brk_tr).to(dev)
    rd_hd = torch.from_numpy(rd_hd).float().to(dev); brk_hd = torch.from_numpy(brk_hd).to(dev)
    rc = ResidualCoupling(cfg["d_slot"]).to(dev)
    opt = torch.optim.Adam(rc.parameters(), lr=1e-3)                  # predictor FROZEN
    sig = (TR["z2"] - TR["z1"]).std().clamp_min(1e-3); n = TR["z1"].shape[0]
    for step in range(steps):
        bi = torch.randint(0, n, (256,), device=dev); act = torch.zeros(256, dtype=torch.long, device=dev)
        inj = rc.inj(rd_tr[bi]); z1m = TR["z1"][bi] + inj
        full = TR["z1"][bi] + m.predictor(torch.stack([TR["z0"][bi], z1m], 1), act, effector_slot=PADDLE_SLOT)
        L_pred = (((full - TR["z2"][bi]) / sig) ** 2).mean()
        pred = full[:, BALL_SLOT]
        dy = yread(pred) - yread(TR["z1"][bi][:, BALL_SLOT]); rev = -dy * torch.sign(TR["vy"][bi]); pres = TR["present"][bi]
        L_gate = (pres * F.relu(MARGIN - rev) + (1 - pres) * F.relu(MARGIN + rev)).mean()
        bl = rc.brk(rd_tr[bi, 0]); L_brk = (pres[:, None] * (bl - brk_tr[bi]) ** 2).sum() / (pres.sum() + 1)
        loss = L_pred + LAM * L_gate + 0.001 * L_brk
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 400 == 0:
            print(f"  step {step:4d} | pred {L_pred.item():.3f} | gate {L_gate.item():.3f} | brk {L_brk.item():.0f}")
    # ---- gates (held-out) ----
    Rball = fit_ball_readout(m, load_records("data/records,data/records_rand", 20), dev, STRIDE)
    act = torch.zeros(HD["z1"].shape[0], dtype=torch.long, device=dev)
    with torch.no_grad():
        inj = rc.inj(rd_hd); full = HD["z1"] + m.predictor(torch.stack([HD["z0"], HD["z1"] + inj], 1), act, effector_slot=PADDLE_SLOT)
        bl = rc.brk(rd_hd[:, 0]).cpu().numpy()
    y0 = Rball(HD["z1"][:, BALL_SLOT].cpu().numpy())[:, 1]; vp = Rball(full[:, BALL_SLOT].cpu().numpy())[:, 1] - y0
    vy = HD["vy"].cpu().numpy(); pres = HD["present"].cpu().numpy() > 0.5
    rev = np.sign(vp) != np.sign(vy)
    pb = float(np.mean(rev[pres])); gh = float(np.mean(rev[~pres]))
    inj_norm = inj.norm(dim=-1).cpu().numpy()                          # (N,5)
    route = inj_norm[pres].mean(0); route_arg = int(np.argmax(route))
    bk = brk_hd.cpu().numpy()
    mut = r2_score(bk[pres], bl[pres]) if pres.sum() > 5 else float("nan")
    print("=" * 74)
    print(f"GEN2 STAGE 2 — coupling on the residual field ({len(pres)} held-out, {int(pres.sum())} present)")
    print(f"  ENACT  present-bounce {pb:.2f} (ref 0.79, bar ≥0.75)  ·  ghost {gh:.3f} (ref 0.044, bar ≤0.06)")
    print(f"  ROUTE  per-slot inj at present: " + " ".join(f"s{k}={route[k]:.2f}" for k in range(5)) + f"  -> argmax slot {route_arg} (ball={BALL_SLOT})  {'✓' if route_arg == BALL_SLOT else '✗ MIS-ROUTED'}")
    print(f"  MUTABLE break-loc R² {mut:.2f} (ref 0.98, bar ≥0.95)")
    ok = pb >= 0.75 and gh <= 0.06 and route_arg == BALL_SLOT and mut >= 0.95
    print(f"  -> {'PASS' if ok else 'CHECK'}  (no region mask, no grid output, dense-residual read)")
    print("=" * 74)
    np.savez("results/gen2_coupling.npz", present_bounce=pb, ghost=gh, route=route, route_arg=route_arg, mutable_r2=mut, ok=ok)
    torch.save({"rc": rc.state_dict(), "config": cfg}, "jepa/gen2_coupling.pt")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", default="0"); ap.add_argument("--variant", default="M")
    ap.add_argument("--mode", default="scatter"); ap.add_argument("--steps", type=int, default=2500)
    a = ap.parse_args()
    if a.stage == "0":
        stage0(variant=a.variant)
    elif a.stage == "nongrid":
        generalization_check(mode=a.mode)
    elif a.stage == "2":
        stage2(steps=a.steps)
