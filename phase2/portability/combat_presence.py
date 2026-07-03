"""
Combat build-10 GATE 3 (probe) — is a mover's near-future DISAPPEARANCE decodable from the bound variable-count
state? Disappearance is the win/lose event (shell vanishes at a tank = hit, at a wall = miss). Before training a
presence/termination head, probe whether the signal is even present: from each bound slot at t (its predicted
representation + position + velocity + nearest-other-mover distance — NO wall-path oracle), decode "this mover's
MOT track is gone within H steps". AP vs base rate, sliced by disappearance TYPE (hit via events vs other). If the
signal is there, the trained head (Gate 3b) is viable.

    python -m portability.combat_presence
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sim import CombatCore
import portability.combat_orientation_state as cos
import portability.combat_episodes as ce
from portability.combat_shells import AIM_CFG
from portability.combat_blob_mot import BlobMOT
from portability.combat_vc import _model_vc, NS, CKPT
from portability.combat_core import STACK, STRIDE

W, H = 200.0, 240.0


def _assign(per_frame, ns=NS):
    """like mot_to_slots but also return per-frame {slot: track_id} and positions, so we can follow a MOVER (not a
    reused slot) and know exactly when its track dies."""
    T = len(per_frame); pos = np.zeros((T, ns, 2), np.float32); pres = np.zeros((T, ns), np.float32)
    sid = [dict() for _ in range(T)]; slot_of = {}
    for t in range(T):
        active = {tid: p for (tid, p, _r) in per_frame[t]}
        for tid in list(slot_of):
            if tid not in active:
                del slot_of[tid]
        used = set(slot_of.values()); free = [s for s in range(ns) if s not in used]
        for tid, p in active.items():
            if tid not in slot_of:
                if not free:
                    continue
                slot_of[tid] = free.pop(0)
            s = slot_of[tid]; pos[t, s] = [p[0] / 84 * 2 - 1, p[1] / 84 * 2 - 1]; pres[t, s] = 1.0; sid[t][s] = tid
        if t > 0:
            for s in range(ns):
                if pres[t, s] == 0:
                    pos[t, s] = pos[t - 1, s]
    return pos, pres, sid


@torch.no_grad()
def gate(n_eps=18, base=85000, H=8):
    dev = cos.get_device()
    m = _model_vc(dev); m.load_state_dict(torch.load(CKPT, map_location=dev)["model"]); m.eval()
    mot = BlobMOT(max_tracks=NS)
    X, Y, isk, grp = [], [], [], []
    for ep in range(n_eps):
        f, tanks, head, a, _ = ce.episode(base + ep, decorrelate=False, policy="aim")
        if len(f) < STACK + H + 3:
            continue
        fr = f.astype(np.float32) / 255.0; per = mot.track(f); pos, pres, sid = _assign(per)
        ids_at = [set(d.values()) for d in sid]
        g = CombatCore(AIM_CFG()); g.reset(base + ep); ev = []
        for t in range(len(a)):
            _i, _r, _d = g.step(int(a[t])); ev.append(list(_i["events"]))
        Z = {}
        for t in range(STACK, len(f) - 1):
            stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            Z[t] = m.bind_cond(torch.from_numpy(stk).float()[None].to(dev), torch.from_numpy(pos[t]).float()[None].to(dev),
                               present=torch.from_numpy(pres[t]).float()[None].to(dev))[0].cpu().numpy()
        for t in range(STACK + 1, len(f) - H - 1):
            zt, zp = Z[t], Z[t - 1]
            win = torch.from_numpy(np.stack([zp, zt])).float()[None].to(dev)
            pr = torch.from_numpy(pres[t]).float()[None].to(dev)
            zpred = zt + m.predictor(win, torch.tensor([int(a[min(t, len(a) - 1)])]).to(dev), present=pr)[0].cpu().numpy()
            for s in range(NS):
                if pres[t, s] < 0.5:
                    continue
                tid = sid[t].get(s)
                if tid is None:
                    continue
                vel = pos[t, s] - pos[t - 1, s]
                others = [np.hypot(pos[t, s, 0] - pos[t, o, 0], pos[t, s, 1] - pos[t, o, 1]) for o in range(NS)
                          if o != s and pres[t, o] > 0.5]
                nd = min(others) if others else 2.0
                X.append(np.concatenate([zpred[s], pos[t, s], vel, [nd]]))
                gone = tid not in set().union(*ids_at[t + 1:t + H + 1]) if t + 1 < len(ids_at) else True
                Y.append(int(gone))
                # was the disappearance a HIT? (a hit event near this slot within H)
                hit = any(("my_hit" in ev[u] or "opp_hit" in ev[u]) for u in range(t, min(t + H, len(ev))))
                isk.append(int(gone and hit)); grp.append(ep)
    X = np.array(X); Y = np.array(Y); isk = np.array(isk); grp = np.array(grp)
    eps = np.unique(grp); cut = eps[int(0.7 * len(eps))]; tr = grp < cut; te = grp >= cut
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X[tr], Y[tr])
    ap = average_precision_score(Y[te], clf.decision_function(X[te])); base_r = Y[te].mean()
    # hit-disappearance specifically
    aph = average_precision_score(isk[te], clf.decision_function(X[te])) if isk[te].sum() > 2 else np.nan
    print("=" * 80)
    print(f"GATE 3 probe — disappearance ≤{H} steps decodable from the bound state? ({len(X)} slot-reads)")
    print("-" * 80)
    print(f"  ANY disappearance:  AP {ap:+.2f}  vs base {base_r:.2f}   ({'ENCODED' if ap > 2*base_r else 'weak'})")
    print(f"  HIT disappearance:  AP {aph:+.2f}  (base {isk[te].mean():.3f})")
    print("-" * 80)
    print(f"  disappearance signal present in the bound state? {'YES → train the presence head (Gate 3b)' if ap > 2*base_r else 'NO — needs wall-field + relational conditioning'}")
    print("=" * 80)


if __name__ == "__main__":
    gate()
