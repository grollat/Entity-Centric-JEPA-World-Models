"""
GATE 1 — Breakout binding, FusedFrontEnd vs the learned-Transporter reference (ball-slot→ball ≈0.97 / off-diag
≈0.12) and the TRUE-seed baseline. Seed the FROZEN Breakout model from FusedFrontEnd (held-out game), bind, and
score the specialization diagonal with slot↔entity matching (FusedFrontEnd assigns slots by track order, not
ball/paddle). Decisive test of whether the explicit tracker matches the learned keypoints' binding precision.

    python -m portability.fused_gate1_breakout
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from scipy.optimize import linear_sum_assignment
from jepa.train import get_device
from jepa.g2b_brickfield import _load_frozen, STACK
from jepa.data import load_records, _replay_single_frames
from jepa.gen1_binding import motion_positions
from portability.fused_frontend import FusedFrontEnd

W, H = 200.0, 240.0; STRIDE = 3
KW = dict(gate_c=2.51, kill_small=4, kill_large=9, confirm=2, min_move=3.13, rho_scale=1.11)
RECS = os.path.join(_PHASE1, "data", "records_rand")
from portability.combat_vc import mot_to_slots


def pin_slots(per_frame, ns=2, gate=10.0):
    """SLOT-LEVEL identity-pin (Part 2, done right): a fixed-count CV tracker on the SAME fused detections. Each
    slot predicts by velocity (tracks smooth fast motion), Hungarian-matches within `gate`; an UNMATCHED slot does
    a bounce-robust second pass (nearest unused detection within 2.5·gate of its LAST position — a bounced ball
    reverses, staying near where it was), then coasts at last pos with damped velocity. Persistence-keyed, general."""
    T = len(per_frame); pos = np.zeros((T, ns, 2), np.float32)
    slots = None
    for t in range(T):
        dets = [np.array([p[0], p[1]], float) for (_id, p, _r) in per_frame[t]]
        if slots is None:
            if len(dets) >= ns:
                slots = [dict(pos=dets[i].copy(), vel=np.zeros(2)) for i in range(ns)]
            pos[t] = (np.array([s["pos"] for s in slots]) if slots else np.zeros((ns, 2))) / 84 * 2 - 1
            continue
        for s in slots:
            s["pred"] = s["pos"] + s["vel"]
        used = set(); matched = set()
        if dets:
            C = np.array([[np.hypot(s["pred"][0] - d[0], s["pred"][1] - d[1]) for d in dets] for s in slots])
            for i, j in zip(*linear_sum_assignment(C)):
                if C[i, j] <= gate:
                    s = slots[i]; q = dets[j]; s["vel"] = 0.5 * s["vel"] + 0.5 * (q - s["pos"]); s["pos"] = q
                    used.add(j); matched.add(i)
            for i, s in enumerate(slots):                    # bounce-robust second pass for unmatched slots
                if i in matched:
                    continue
                cand = [(np.hypot(s["pos"][0] - dets[j][0], s["pos"][1] - dets[j][1]), j)
                        for j in range(len(dets)) if j not in used]
                cand = [c for c in cand if c[0] <= 2.5 * gate]
                if cand:
                    _, j = min(cand); q = dets[j]; s["vel"] = q - s["pos"]; s["pos"] = q; used.add(j); matched.add(i)
        for i, s in enumerate(slots):
            if i not in matched:
                s["vel"] = s["vel"] * 0.5                     # coast: stay at last pos, damp velocity
        pos[t] = np.array([s["pos"] for s in slots]) / 84 * 2 - 1
    return pos


@torch.no_grad()
def _bind_all(m, dev, n_eps=20):
    recs = load_records(RECS, n_eps)
    S = {"fused": [], "fused_pinned": [], "fused_oracleID": [], "true": [], "motion": []}; Bx, By, Px = [], [], []
    for rec in recs:
        f, s = _replay_single_frames(rec)
        per = FusedFrontEnd(**KW).track(f)                                             # SAME centroids for all
        sp_fused = mot_to_slots(per, ns=2)[0]                                          # unpinned (track-id, churns)
        sp_pinned = pin_slots(per, ns=2)                                               # self-contained NN pin
        for t in range(STACK * STRIDE, len(s) - 1, STRIDE):
            if not s[t]["launched"]:
                continue
            idx = [max(0, t - (STACK - 1 - k) * STRIDE) for k in range(STACK)]
            obs = torch.from_numpy(f[idx].astype(np.float32) / 255.0)[None].to(dev)
            tp = np.array([[s[t]["ball"]["x"] / W * 2 - 1, s[t]["ball"]["y"] / H * 2 - 1],
                          [s[t]["paddle"]["x"] / W * 2 - 1, 220 / H * 2 - 1]], np.float32)
            # ORACLE-IDENTITY pin: assign the fused detection nearest each TRUE entity → perfect identity, SAME
            # (noisy) fused centroids ⇒ isolates centroid PRECISION from identity churn (clean, no init fragility).
            dets = [(p[0], p[1]) for (_id, p, _r) in per[t]]
            if dets:
                bx84, by84 = s[t]["ball"]["x"] / W * 84, s[t]["ball"]["y"] / H * 84
                px84, py84 = s[t]["paddle"]["x"] / W * 84, 220 / H * 84
                db = min(dets, key=lambda d: np.hypot(d[0] - bx84, d[1] - by84))
                dp = min(dets, key=lambda d: np.hypot(d[0] - px84, d[1] - py84))
                sp_orc = np.array([[db[0] / 84 * 2 - 1, db[1] / 84 * 2 - 1], [dp[0] / 84 * 2 - 1, dp[1] / 84 * 2 - 1]], np.float32)
            else:
                sp_orc = tp
            seeds = {"fused": sp_fused[t], "fused_pinned": sp_pinned[t], "fused_oracleID": sp_orc,
                     "true": tp, "motion": motion_positions(f[t])}
            for k, sp in seeds.items():
                S[k].append(m.bind_cond(obs, torch.from_numpy(sp.astype(np.float32))[None].to(dev))[0].cpu().numpy())
            Bx.append(s[t]["ball"]["x"]); By.append(s[t]["ball"]["y"]); Px.append(s[t]["paddle"]["x"])
    return {k: np.array(v) for k, v in S.items()}, np.array(Bx), np.array(Px)


def _r2(X, y):
    X = np.nan_to_num(np.clip(X, -50, 50))
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
    mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd < 1e-4] = 1
    return r2_score(yte, Ridge(1.0).fit((Xtr - mu) / sd, ytr).predict((Xte - mu) / sd))


def spec(S, Bx, Px, label):
    K = S.shape[1]
    R = np.array([[_r2(S[:, s], Bx), _r2(S[:, s], Px)] for s in range(K)])      # (K,2) slot→[ball,paddle]
    ri, ci = linear_sum_assignment(-R); a = {int(s): int(e) for s, e in zip(ri, ci)}   # slot→entity
    bslot = [s for s, e in a.items() if e == 0][0]; pslot = [s for s, e in a.items() if e == 1][0]
    bb, bp = R[bslot, 0], R[bslot, 1]; pp = R[pslot, 1]
    print(f"  {label:24s} ball-slot[ball {bb:+.2f} / paddle {bp:+.2f}]  paddle-slot[paddle {pp:+.2f}]  "
          f"sep {bb - bp:+.2f}")
    return dict(ball=float(bb), ball_off=float(bp), paddle=float(pp))


def run():
    dev = get_device(); m, _ = _load_frozen(os.path.join(_PHASE1, "jepa", "entity_jepa_phaseB1_motion.pt"), dev); m.eval()
    S, Bx, Px = _bind_all(m, dev)
    print("=" * 84)
    print(f"GATE 1 — Breakout binding ({len(Bx)} frames). Target: ball-slot→ball ≈0.97, separated.")
    print("-" * 84)
    res = {k: spec(S[k], Bx, Px, k.upper()) for k in ["true", "motion", "fused", "fused_pinned", "fused_oracleID"]}
    print("-" * 84)
    unp = res["fused"]["ball"]; orc = res["fused_oracleID"]["ball"]
    # oracle-identity isolates centroid precision (perfect identity). High → churn was the loss; low → centroid.
    if orc >= 0.90:
        verdict = f"CHURN-DOMINATED — oracle-identity recovers {orc:+.2f} (≳0.90) from unpinned {unp:+.2f} → the fused CENTROIDS are precise; the loss is identity churn → PART 2 (persistence-keyed pin)"
    elif orc <= 0.80:
        verdict = f"CENTROID-DOMINATED — oracle-identity {orc:+.2f} (≤0.80) still short of +1.00 even with perfect identity → the fused centroid lacks sub-pixel precision → STOP (learned tracker is the one-mechanism path)"
    else:
        verdict = f"MIXED — oracle-identity {orc:+.2f} (0.80–0.90) → both identity and precision contribute"
    print(f"  PART-1 SPLIT (oracle-ID isolates centroid): unpinned {unp:+.2f}  →  oracle-ID {orc:+.2f}  (fixed-count ref +1.00)")
    print(f"  {verdict}")
    print("=" * 84)
    return res


if __name__ == "__main__":
    run()
