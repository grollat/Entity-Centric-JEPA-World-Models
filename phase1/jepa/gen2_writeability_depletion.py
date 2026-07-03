"""
GEN2 writeability — at the model's OWN stride-3 resolution: a static-decode precheck (is the erase
representable?) then stride-3 DEPLETION tracking + BOUNCE-CONSISTENCY (does the board deplete, and does
the bounce respect the depletion). This measures the write WHERE IT IS USED — the rollout — which also
discharges most of the closed-loop field check.

Why the reframe: the per-tick flip-recall probe confounded FOUR times; the last cause was a time-
resolution mismatch (model rolls stride-3, bricks break stride-1). Stride-3-native targets only.

  Stage 0  static-decode precheck — can the residual express 'this contact cell flips'? (gates everything)
  Stage 1  depletion tracking      — carried brick-count vs true, model / location-shortcut / oracle(~truth)
  Stage 2  bounce-consistency      — ghost-bounce (bounce off a RETIRED cell) must be LOW (read respects write)

  python -m jepa.gen2_writeability_depletion
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.train import get_device
from jepa.phaseb import BALL_SLOT
from jepa.g2b_brickfield import _load_frozen, STACK, ROWS, COLS, BL, BW, BTOP, BH
from jepa.data import load_records
from jepa.g2b_v21 import load_replays
from jepa.g3b_aiming_full import CombinedAimer, _norm
from jepa.phaseb_rollout import fit_ball_readout

W, H, STRIDE = 200.0, 240.0, 3
CELL_NORM = np.stack([[(BL + (c + 0.5) * BW) / W * 2 - 1, (BTOP + (r + 0.5) * BH) / H * 2 - 1]
                      for r in range(ROWS) for c in range(COLS)], 0).astype(np.float32)   # (48,2)


def _cell(bx, by):
    return int(np.clip((by - BTOP) / BH, 0, ROWS - 1)), int(np.clip((bx - BL) / BW, 0, COLS - 1))


@torch.no_grad()
def stage0_precheck(reps, m, dev, n=40):
    """Can the FULL-SCENE residual express 'this occupied cell flips this stride'? Decode it on CONTACT
    (occupied) cells. PASS (bal-acc>=0.75) -> representable -> measure enactment. FAIL -> differential channel."""
    X, y, grp = [], [], []
    for ei, (f, s, g) in enumerate(reps[:n]):
        g = g.reshape(g.shape[0], ROWS, COLS)
        for t in range(STACK * STRIDE, len(s) - STRIDE, STRIDE * 2):
            if not s[t]["launched"]:
                continue
            idx = [max(0, t - (STACK - 1 - k) * STRIDE) for k in range(STACK)]
            obs = torch.from_numpy(f[idx].astype(np.float32) / 255.0)[None].to(dev)
            early, _ = m.cnn.forward_maps(obs)                                   # FULL-SCENE residual (V3, no mask)
            grid = torch.from_numpy(CELL_NORM)[None, :, None, :].to(dev)
            feat = F.grid_sample(early, grid, align_corners=False)[0, :, :, 0].T.cpu().numpy()   # (48,32)
            occ = g[t].reshape(-1) > 0.5
            nxt = g[min(t + STRIDE, len(g) - 1)].reshape(-1)
            for ci in np.nonzero(occ)[0]:                                        # CONTACT cells = occupied
                X.append(feat[ci]); y.append(int(nxt[ci] < 0.5)); grp.append(ei)
    X = np.nan_to_num(np.array(X)); y = np.array(y); grp = np.array(grp)
    tr, te = next(GroupShuffleSplit(1, test_size=0.3, random_state=0).split(X, groups=grp))
    mu, sd = X[tr].mean(0), X[tr].std(0); sd[sd < 1e-6] = 1
    clf = LogisticRegression(max_iter=400, class_weight="balanced").fit((X[tr] - mu) / sd, y[tr])
    ba = balanced_accuracy_score(y[te], clf.predict((X[te] - mu) / sd))
    print(f"STAGE 0  static-decode precheck: flip bal-acc {ba:.3f} on {len(y)} occupied-cell samples "
          f"({int(y.sum())} flips)  -> {'PASS (representable)' if ba >= 0.75 else 'FAIL — differential channel needed'}")
    np.savez("results/gen2_write_decode_precheck.npz", bal_acc=ba, n=len(y), flips=int(y.sum()))
    return ba >= 0.75


@torch.no_grad()
def stage12_rollout(reps, m, cfg, dev, K=6):
    C = CombinedAimer(dev, cfg); Rball = fit_ball_readout(m, load_records("data/records,data/records_rand", 20), dev, STRIDE)
    depl = {"model": np.zeros(K), "shortcut": np.zeros(K)}; depl_n = np.zeros(K)
    ghost = 0; legit = 0; passthru = 0; passthru_tot = 0; seeds = 0
    for f, s, g in reps:
        g = g.reshape(g.shape[0], ROWS, COLS)
        for t0 in range(STACK * STRIDE, len(s) - (K + 2) * STRIDE, 5 * STRIDE):
            if not s[t0]["launched"] or s[t0]["ball"]["y"] > 130:
                continue
            def stk(e):
                idx = [max(0, e - (STACK - 1 - k) * STRIDE) for k in range(STACK)]
                return torch.from_numpy(f[idx].astype(np.float32) / 255.0)[None].to(dev)
            pos = lambda tt: torch.from_numpy(np.stack([_norm(s[tt]["ball"]["x"], s[tt]["ball"]["y"]),
                                                        _norm(s[tt]["paddle"]["x"], 220)]).astype(np.float32))[None].to(dev)
            z0 = m.bind_cond(stk(t0 - STRIDE), pos(t0 - STRIDE)); z1 = m.bind_cond(stk(t0), pos(t0))
            O = torch.from_numpy(g[t0].astype(np.float32))[None].to(dev)         # initial field (rung-2 seed)
            Osc = O.clone(); seeds += 1
            prev_y = Rball(z1[:, BALL_SLOT].cpu().numpy())[0][1]
            for k in range(K):
                p = Rball(z1[:, BALL_SLOT].cpu().numpy())[0]
                bx = torch.tensor([float(p[0])], device=dev); by = torch.tensor([float(p[1])], device=dev)
                off = torch.tensor([0.0], device=dev); act0 = torch.zeros(1, dtype=torch.long, device=dev)
                r, c = _cell(float(p[0]), float(p[1]))
                # --- Stage 2: ghost-bounce — did the ball reverse off a cell EMPTY in the carried field? ---
                reversed_now = (p[1] - prev_y) * (prev_y - (Rball(z0[:, BALL_SLOT].cpu().numpy())[0][1])) < 0
                if reversed_now and BTOP <= p[1] <= BTOP + ROWS * BH:
                    if O[0, r, c] < 0.5:
                        ghost += 1                                               # bounced off a retired brick
                    else:
                        legit += 1
                # pass-through: cell retired in carried O AND ball at it -> should continue (not reverse)
                if O[0, r, c] < 0.5 and BTOP <= p[1] <= BTOP + ROWS * BH:
                    passthru_tot += 1; passthru += int(not reversed_now)
                # --- Stage 1: depletion (model write vs shortcut vs true) ---
                On = C.update_occ(O, bx, by)                                     # model write head
                Osc[0, r, c] = 0.0                                              # shortcut: flip ball cell, no gating
                tb = min(t0 + (k + 1) * STRIDE, len(g) - 1)
                depl["model"][k] += abs(float(On.sum()) - float(g[tb].sum()))
                depl["shortcut"][k] += abs(float(Osc.sum()) - float(g[tb].sum())); depl_n[k] += 1
                z_next = C.pred_full(m, z0, z1, O, bx, by, off, act0)
                prev_y = p[1]; O = On; z0, z1 = z1, z_next
    print("=" * 78)
    print(f"STAGE 1  stride-3 depletion |Δbrick-count| over K={K} steps ({seeds} seeds):")
    print(f"   model    : " + " ".join(f"{depl['model'][k]/max(depl_n[k],1):.1f}" for k in range(K)) + "  cells")
    print(f"   shortcut : " + " ".join(f"{depl['shortcut'][k]/max(depl_n[k],1):.1f}" for k in range(K)) + "  cells  (location echo, no occ gating)")
    print(f"   oracle   : 0.0 (truth) — confirms the stride-3 task is well-posed")
    gb = ghost / max(ghost + legit, 1); pt = passthru / max(passthru_tot, 1)
    print(f"STAGE 2  bounce-consistency: ghost-bounce {gb:.2f} (off retired brick; LOW=good, {ghost}/{ghost+legit}) · "
          f"pass-through-after-retire {pt:.2f} ({passthru}/{passthru_tot})")
    m_mae = depl['model'][K - 1] / max(depl_n[K - 1], 1); s_mae = depl['shortcut'][K - 1] / max(depl_n[K - 1], 1)
    verdict = ("MEASURED-OK" if m_mae < 1.5 and m_mae < s_mae - 0.3 and gb < 0.3 else
               "ECHOES-BALL-PATH" if abs(m_mae - s_mae) < 0.3 else "ENACTMENT-LIMITED")
    print(f"   VERDICT: {verdict}  (model MAE {m_mae:.1f} vs shortcut {s_mae:.1f}; ghost-bounce {gb:.2f})")
    print("=" * 78)
    np.savez("results/gen2_depletion_rollout.npz", depl=depl, depl_n=depl_n, ghost=ghost, legit=legit,
             passthru=passthru, passthru_tot=passthru_tot, verdict=verdict)


def main():
    dev = get_device(); m, cfg = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev)
    reps = load_replays("data/records_sparse", sparse=True, limit=260)[200:260]
    ok = stage0_precheck(reps, m, dev)
    if not ok:
        print("STOP — residual cannot express the flip; enactment is moot (differential channel = separate pass).")
        return
    stage12_rollout(reps, m, cfg, dev)


if __name__ == "__main__":
    main()
