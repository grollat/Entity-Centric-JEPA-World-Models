"""
CHEAP de-risk before folding the phase-1 field coupling into the Combat predictor: is the WALL FIELD the missing
signal for shell DISAPPEARANCE? A shell vanishes at a wall; if a pixels-derived wall-occupancy LOOKUP at the shell's
rolled position predicts disappearance, then wiring the (already-built) gated field coupling is the right lever.

Occupancy = pixels-only, generic: the STATIC structure (median frame over the episode — walls persist, tanks/shells
move out). Three disappearance signals compared (AP vs true MOT 1→0 over a horizon):
  • decoder MASK MASS (current, no field)            — slot-attention presence
  • field lookup at the TRUE rolled shell position    — isolates the field SIGNAL from rollout error
  • field lookup at the MODEL rolled shell position    — realistic (what the wired coupling would ride on)

    python -m portability.combat_field_probe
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
import portability.combat_episodes as ce
import portability.combat_orientation_state as cos
from portability.combat_vc import mot_to_slots, NS
from portability.combat_blob_mot import BlobMOT
from portability.combat_vc_ori import _model, CKPT
from portability.combat_core import STACK, STRIDE

dev = cos.get_device(); W, H = 200.0, 240.0; ROLL = 5


def occ_lookup(occ, x, y):
    fx = int(np.clip(x / W * 84, 0, 83)); fy = int(np.clip(y / H * 84, 0, 83)); return float(occ[fy, fx])


@torch.no_grad()
def fit_readout(m, mot, n_eps=25, base=60000):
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


@torch.no_grad()
def run(n_eps=120, base=21000):
    m = _model(dev); m.load_state_dict(torch.load(CKPT, map_location=dev)["model"]); m.eval()
    mot = BlobMOT(max_tracks=NS); R = fit_readout(m, mot)
    y, s_mask, s_ftrue, s_fmodel = [], [], [], []
    for ep in range(n_eps):
        f, tanks, head, a, shells = ce.episode(base + ep, policy="aim")
        if len(f) < STACK + ROLL * STRIDE + 2:
            continue
        fr = f.astype(np.float32) / 255.0; pos, pres = mot_to_slots(mot.track(f), ns=NS)
        occ = np.median(f.astype(np.float32), axis=0)                          # STATIC structure = walls (pixels-only)
        is_shell = np.zeros((len(f), NS), bool); shvel = {}
        for t in range(len(f)):
            for s in range(NS):
                if pres[t, s] < 0.5:
                    continue
                sx, sy = (pos[t, s, 0] + 1) / 2 * W, (pos[t, s, 1] + 1) / 2 * H
                dt = min(np.hypot(sx - tanks[t, e, 0], sy - tanks[t, e, 1]) for e in range(2))
                ds = [np.hypot(sx - x, sy - y) for x, y, *_ in shells[t]]
                if ds and min(ds) < dt:
                    is_shell[t, s] = True; shvel[(t, s)] = shells[t][int(np.argmin(ds))]   # (x,y,vx,vy,owner)
        Z = {}
        for t in range(STACK, len(f) - 1):
            stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            Z[t] = m.bind_cond(torch.from_numpy(stk).float()[None].to(dev), torch.from_numpy(pos[t]).float()[None].to(dev),
                               present=torch.from_numpy(pres[t]).float()[None].to(dev))[0].cpu().numpy()
        for t in range(STACK + 1, len(f) - 1 - ROLL * STRIDE):
            win = [torch.from_numpy(Z[t - 1]).float()[None].to(dev), torch.from_numpy(Z[t]).float()[None].to(dev)]
            minmass = np.full(NS, 1e9); fmodel = np.zeros(NS)
            for i in range(ROLL):
                out = m.predictor(torch.stack(win, 1), torch.tensor([int(a[min(t + i, len(a) - 1)])]).to(dev), present=None)[0].cpu().numpy()
                zhat = win[-1][0].cpu().numpy() + out; zt = torch.from_numpy(zhat).float()[None].to(dev); win = [win[1], zt]
                minmass = np.minimum(minmass, m.decoder(zt)[1][0, :, 0].sum((-1, -2)).cpu().numpy())
                P = R.predict(zhat)                                            # (NS,2) decoded world pos
                for s in range(NS):
                    fmodel[s] = max(fmodel[s], occ_lookup(occ, P[s, 0], P[s, 1]))
            tt = min(t + ROLL * STRIDE, len(pres) - 1)
            for s in range(NS):
                if pres[t, s] > 0.5 and is_shell[t, s] and (t, s) in shvel:
                    y.append(int(pres[tt, s] < 0.5)); s_mask.append(-minmass[s]); s_fmodel.append(fmodel[s])
                    x0, y0, vx, vy = shvel[(t, s)][:4]; ft = 0.0               # field lookup along the TRUE roll
                    for j in range(1, ROLL * STRIDE + 1):
                        ft = max(ft, occ_lookup(occ, x0 + vx * j, y0 + vy * j))
                    s_ftrue.append(ft)
    y = np.array(y)
    ap = lambda sc: average_precision_score(y, np.array(sc)) if y.sum() > 2 else np.nan
    comb = -np.array(s_mask) * 0 + np.array(s_fmodel)                          # field alone (model pos)
    print("=" * 84)
    print(f"FIELD-SIGNAL PROBE for shell disappearance — {len(y)} points, {int(y.sum())} disappearances (base {y.mean():.2f})")
    print("-" * 84)
    print(f"  decoder MASK MASS (no field):                 AP {ap(s_mask):+.2f}")
    print(f"  field lookup @ TRUE rolled position:          AP {ap(s_ftrue):+.2f}   (isolates the field signal)")
    print(f"  field lookup @ MODEL rolled position:         AP {ap(s_fmodel):+.2f}   (what the wired coupling rides on)")
    print(f"  mask mass + field(model) combined:            AP {ap(list(np.array(s_mask) + 0.0) ) if False else ap(list((np.array(s_mask)-np.array(s_mask).mean())/(np.array(s_mask).std()+1e-6) + (np.array(s_fmodel)-np.array(s_fmodel).mean())/(np.array(s_fmodel).std()+1e-6))):+.2f}")
    print("=" * 84)


if __name__ == "__main__":
    run()
