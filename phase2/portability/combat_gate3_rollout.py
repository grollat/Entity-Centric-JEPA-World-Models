"""
GATE 3 — HIT/MISS as an OCCURRENT, validated by ROLLOUT of continuants (the banked BFO method: occurrents are NOT
single-frame-decodable; roll the world model and check the predicted POSITIONS of the continuants realize the event).
A hit = a shell's rolled trajectory reaches the TARGET tank's rolled position (entity×entity coincidence, sim rule:
|dx|<tank/2 and |dy|<tank/2); a miss = it reaches a wall / never gets close. TWO directions:
  • MY SHOT HITS  : player shell (owner 0) → opponent tank.
  • I GET HIT     : opponent shell (owner 1) → player tank.
Model = unified entity_jepa_combat_vc_ori.pt (tanks+shells bound). Compared to a CV baseline (extrapolate the
DETECTED shell+tank at constant velocity) — does the learned rollout beat naive extrapolation? True hit label is
the sim's own kinematic rule on true state (eval-only reference). aim policy → both owners fire+hit+miss.

    python -m portability.combat_gate3_rollout
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
from sim import CombatCore
import portability.combat_episodes as ce
import portability.combat_orientation_state as cos
from portability.combat_vc import mot_to_slots, NS
from portability.combat_blob_mot import BlobMOT
from portability.combat_vc_ori import _model, CKPT, AIM
from portability.combat_core import STACK, STRIDE

dev = cos.get_device(); W, H = 200.0, 240.0; ROLL = 8; HALF = 6.0          # tank/2 hit half-box


@torch.no_grad()
def fit_readout(m, mot, n_eps=30, base=60000):
    Xs, Ys = [], []
    for ep in range(n_eps):
        f, tanks, head, a, shells = ce.episode(base + ep, policy="aim")
        if len(f) < STACK + 2:
            continue
        fr = f.astype(np.float32) / 255.0; pos, pres = mot_to_slots(mot.track(f), ns=NS)
        for t in range(STACK, len(f) - 1):
            stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            Z = m.bind_cond(torch.from_numpy(stk).float()[None].to(dev), torch.from_numpy(pos[t]).float()[None].to(dev),
                            present=torch.from_numpy(pres[t]).float()[None].to(dev))[0].cpu().numpy()
            ents = np.array([list(tanks[t, 0, :2]), list(tanks[t, 1, :2])] + [[s[0], s[1]] for s in shells[t]])
            for s in range(NS):
                if pres[t, s] < 0.5:
                    continue
                sx, sy = (pos[t, s, 0] + 1) / 2 * W, (pos[t, s, 1] + 1) / 2 * H
                Xs.append(Z[s]); Ys.append(ents[int(np.argmin([np.hypot(sx - ex, sy - ey) for ex, ey in ents]))])
    return Ridge(alpha=10.0).fit(np.array(Xs), np.array(Ys))


def _true_hit(g, sh, tank_future, horizon):
    """sim's own kinematic rule: roll the true shell (wall-aware substeps); hit iff it enters the target half-box."""
    x, y, vx, vy = sh; sub = g.cfg.substeps
    for k in range(horizon):
        for _ in range(sub):
            x += vx / sub; y += vy / sub
            if g._is_wall(x, y):
                return 0
        if k < len(tank_future):
            tx, ty = tank_future[k]
            if abs(x - tx) < HALF and abs(y - ty) < HALF:
                return 1
    return 0


@torch.no_grad()
def run(n_eps=80, base=21000):
    m = _model(dev); m.load_state_dict(torch.load(CKPT, map_location=dev)["model"]); m.eval()
    mot = BlobMOT(max_tracks=NS); R = fit_readout(m, mot)
    rows = []                                                                  # (owner, model_dist, cv_dist, true_hit)
    for ep in range(n_eps):
        f, tanks, head, a, shells = ce.episode(base + ep, policy="aim")
        if len(f) < STACK + ROLL * STRIDE + 2:
            continue
        fr = f.astype(np.float32) / 255.0; pos, pres = mot_to_slots(mot.track(f), ns=NS)
        g = CombatCore(AIM()); g.reset(base + ep)                             # walls (static) for the true roll
        Z = {}
        for t in range(STACK, len(f) - 1):
            stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            Z[t] = m.bind_cond(torch.from_numpy(stk).float()[None].to(dev), torch.from_numpy(pos[t]).float()[None].to(dev),
                               present=torch.from_numpy(pres[t]).float()[None].to(dev))[0].cpu().numpy()
        for t in range(STACK + 1, len(f) - 2):     # allow near-END events — a HIT ends the episode, so hit-shells
                                                     # live in the final frames; the model/kinematic rolls need no
                                                     # future recorded frames (target future clamps to last known)
            for s in range(NS):
                if not (pres[t, s] > 0.5 and pres[t - 1, s] < 0.5):
                    continue
                sx, sy = (pos[t, s, 0] + 1) / 2 * W, (pos[t, s, 1] + 1) / 2 * H
                sh = shells[t]
                if not sh:
                    continue
                k = int(np.argmin([np.hypot(sx - x, sy - y) for x, y, *_ in sh]))
                tx0, ty0, tvx, tvy = sh[k]
                if np.hypot(sx - tx0, sy - ty0) > 12 or np.hypot(tvx, tvy) < 1e-3:
                    continue
                owner = 0 if abs(tx0 - tanks[t, 0, 0]) + abs(ty0 - tanks[t, 0, 1]) < \
                              abs(tx0 - tanks[t, 1, 0]) + abs(ty0 - tanks[t, 1, 1]) else 1
                tgt_e = 1 - owner                                              # target tank entity index
                # target SLOT = tank slot (0/1) whose seed pos is nearest the true target at t
                tgt_true = tanks[t, tgt_e, :2]
                cand = [(np.hypot((pos[t, q, 0] + 1) / 2 * W - tgt_true[0], (pos[t, q, 1] + 1) / 2 * H - tgt_true[1]), q)
                        for q in range(2) if pres[t, q] > 0.5]
                if not cand:
                    continue
                tslot = min(cand)[1]
                # TRUE hit label (sim kinematic rule)
                tfut = [tanks[min(t + 1 + j, len(tanks) - 1), tgt_e, :2] for j in range(ROLL * STRIDE)]
                y_hit = _true_hit(g, (tx0, ty0, tvx, tvy), tfut, ROLL * STRIDE)
                # MODEL rollout: closest approach of decoded shell to decoded target tank
                win = [torch.from_numpy(Z[t - 1]).float()[None].to(dev), torch.from_numpy(Z[t]).float()[None].to(dev)]
                pmask = torch.from_numpy(pres[t]).float()[None].to(dev); md = 1e9
                for i in range(ROLL):
                    out = m.predictor(torch.stack(win, 1), torch.tensor([int(a[min(t + i, len(a) - 1)])]).to(dev),
                                      present=pmask)[0].cpu().numpy()
                    zhat = win[-1][0].cpu().numpy() + out; win = [win[1], torch.from_numpy(zhat).float()[None].to(dev)]
                    ps = R.predict(zhat[s][None])[0]; pt = R.predict(zhat[tslot][None])[0]
                    md = min(md, max(abs(ps[0] - pt[0]), abs(ps[1] - pt[1])))
                # CV baseline: extrapolate DETECTED shell+target at constant velocity
                sv = (pos[t, s] - pos[t - 1, s]) * [W / 2, H / 2]; tv = (pos[t, tslot] - pos[t - 1, tslot]) * [W / 2, H / 2]
                sp0 = np.array([sx, sy]); tp0 = np.array([(pos[t, tslot, 0] + 1) / 2 * W, (pos[t, tslot, 1] + 1) / 2 * H])
                cvd = min(max(abs((sp0 + sv * j)[0] - (tp0 + tv * j)[0]), abs((sp0 + sv * j)[1] - (tp0 + tv * j)[1]))
                          for j in range(1, ROLL * STRIDE + 1))
                rows.append((owner, md, cvd, y_hit))
    rows = np.array(rows, float)
    print("=" * 86)
    print(f"GATE 3 — HIT/MISS by ROLLOUT of continuants (unified model). {len(rows)} shell events, horizon {ROLL*STRIDE} frames.")
    print("-" * 86)
    for owner, name in [(0, "MY SHOT HITS   (player→opponent)"), (1, "I GET HIT      (opponent→player)")]:
        r = rows[rows[:, 0] == owner]
        if len(r) < 5 or r[:, 3].sum() < 2:
            print(f"  {name}: too few events ({len(r)}, {int(r[:,3].sum())} hits)"); continue
        y = r[:, 3]; ap_m = average_precision_score(y, -r[:, 1]); ap_cv = average_precision_score(y, -r[:, 2])
        dh, dm = r[y == 1, 1].mean(), r[y == 0, 1].mean()
        print(f"  {name}: {len(r)} shells, {int(y.sum())} true hits (base {y.mean():.2f})")
        print(f"      MODEL-rollout predicts hit: AP {ap_m:+.2f}   (CV-extrapolation baseline AP {ap_cv:+.2f})")
        print(f"      predicted closest-approach: {dh:.1f}px on true HITS  vs  {dm:.1f}px on MISSES  "
              f"(separated {'YES' if dh < dm - 3 else 'weak'})")
    print("=" * 86)


if __name__ == "__main__":
    run()
