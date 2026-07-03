"""
THE FIRE-ROLLOUT TEST (grollat's real question): given a fired shell, when we ROLL the world model forward, does
the predicted shell (1) stay DETECTED/present and (2) move in a SOMEWHAT GOOD DIRECTION — i.e. along the actual
firing orientation? We already BIND+decode shells (Gate-2 / BFO shell-pos R²+0.59), so this just rolls that bound
shell with the VC relational predictor and compares the PREDICTED trajectory direction to the TRUE shell velocity.

  metric Q1 (detected):  model keeps the shell slot moving over the roll (predicted |displacement| above noise)
  metric Q2 (direction): cos( predicted shell displacement , true shell velocity )   vs the MOT-observed ceiling

Eval-only true state (shell velocity, heading) used only as the reference — never fed to the model. shoot policy
→ clean player-only shells. No new detector (grollat: don't add complexity).

    python -m portability.combat_fire_rollout
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from sklearn.linear_model import Ridge
import portability.combat_episodes as ce
import portability.combat_orientation_state as cos
from portability.combat_vc import _model_vc, mot_to_slots, NS
from portability.combat_blob_mot import BlobMOT
from portability.combat_core import STACK, STRIDE

HERE = os.path.dirname(os.path.abspath(__file__)); VC_CKPT = os.path.join(HERE, "entity_jepa_combat_vc.pt")
dev = cos.get_device(); W, H = 200.0, 240.0; ROLL = 5


def _ang(dx, dy):
    return np.arctan2(dy, dx)


@torch.no_grad()
def fit_readout(m, mot, n_eps=30, base=60000):
    """slot → TRUE world (x,y) px, fit on present slots matched to the nearest true entity (tanks+shells)."""
    Xs, Ys = [], []
    for ep in range(n_eps):
        f, tanks, head, a, shells = ce.episode(base + ep, policy="shoot")
        if len(f) < STACK + 2:
            continue
        fr = f.astype(np.float32) / 255.0; pos, pres = mot_to_slots(mot.track(f), ns=NS)
        for t in range(STACK, len(f) - 1):
            stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            Z = m.bind_cond(torch.from_numpy(stk).float()[None].to(dev), torch.from_numpy(pos[t]).float()[None].to(dev),
                            present=torch.from_numpy(pres[t]).float()[None].to(dev))[0].cpu().numpy()
            ents = [(tanks[t, 0, 0], tanks[t, 0, 1]), (tanks[t, 1, 0], tanks[t, 1, 1])] + [(s[0], s[1]) for s in shells[t]]
            ents = np.array(ents)
            for s in range(NS):
                if pres[t, s] < 0.5:
                    continue
                sx, sy = (pos[t, s, 0] + 1) / 2 * W, (pos[t, s, 1] + 1) / 2 * H
                j = int(np.argmin([np.hypot(sx - ex, sy - ey) for ex, ey in ents]))
                Xs.append(Z[s]); Ys.append(ents[j])
    R = Ridge(alpha=10.0).fit(np.array(Xs), np.array(Ys)); return R


@torch.no_grad()
def run(n_eps=40, base=98000):
    m = _model_vc(dev); m.load_state_dict(torch.load(VC_CKPT, map_location=dev)["model"]); m.eval()
    mot = BlobMOT(max_tracks=NS); R = fit_readout(m, mot)
    cos_pred, cos_mot, mag_pred, mag_mot, n_events = [], [], [], [], 0
    persist = 0
    for ep in range(n_eps):
        f, tanks, head, a, shells = ce.episode(base + ep, policy="shoot")
        if len(f) < STACK + ROLL * STRIDE + 2:
            continue
        fr = f.astype(np.float32) / 255.0; pos, pres = mot_to_slots(mot.track(f), ns=NS)
        # bind all frames
        Z = {}
        for t in range(STACK, len(f) - 1):
            stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            Z[t] = m.bind_cond(torch.from_numpy(stk).float()[None].to(dev), torch.from_numpy(pos[t]).float()[None].to(dev),
                               present=torch.from_numpy(pres[t]).float()[None].to(dev))[0].cpu().numpy()
        # find SHELL appearance events: a slot newly present whose nearest true entity is a shell
        for t in range(STACK + 1, len(f) - 1 - ROLL * STRIDE):
            for s in range(NS):
                if not (pres[t, s] > 0.5 and pres[t - 1, s] < 0.5):
                    continue
                sx, sy = (pos[t, s, 0] + 1) / 2 * W, (pos[t, s, 1] + 1) / 2 * H
                sh = shells[t]
                if not sh:
                    continue
                k = int(np.argmin([np.hypot(sx - x, sy - y) for x, y, *_ in sh]))
                tx, ty, tvx, tvy = sh[k]
                if np.hypot(sx - tx, sy - ty) > 12 or np.hypot(tvx, tvy) < 1e-3:
                    continue                                              # the new slot isn't a shell
                ref = _ang(tvx, tvy)                                       # TRUE firing direction
                # ROLL the world model forward from this slot's binding, keeping the present mask of frame t
                win = [torch.from_numpy(Z[t - 1]).float()[None].to(dev), torch.from_numpy(Z[t]).float()[None].to(dev)]
                presmask = torch.from_numpy(pres[t]).float()[None].to(dev)
                p0 = R.predict(Z[t][s][None])[0]; pcur = p0.copy()
                for i in range(ROLL):
                    out = m.predictor(torch.stack(win, 1), torch.tensor([int(a[min(t + i, len(a) - 1)])]).to(dev),
                                      present=presmask)[0].cpu().numpy()
                    zhat = win[-1][0].cpu().numpy() + out
                    win = [win[1], torch.from_numpy(zhat).float()[None].to(dev)]
                    pcur = R.predict(zhat[s][None])[0]
                pred_disp = pcur - p0
                # MOT-observed displacement over the same span (the achievable ceiling)
                tt = min(t + ROLL * STRIDE, len(f) - 1)
                mot_disp = np.array([(pos[tt, s, 0] - pos[t, s, 0]) / 2 * W, (pos[tt, s, 1] - pos[t, s, 1]) / 2 * H]) \
                    if pres[tt, s] > 0.5 else None
                if np.hypot(*pred_disp) > 1.0:
                    persist += 1
                cos_pred.append(np.cos(_ang(*pred_disp) - ref)); mag_pred.append(np.hypot(*pred_disp))
                if mot_disp is not None and np.hypot(*mot_disp) > 1e-3:
                    cos_mot.append(np.cos(_ang(*mot_disp) - ref)); mag_mot.append(np.hypot(*mot_disp))
                n_events += 1
    cp, cm = np.array(cos_pred), np.array(cos_mot)
    print("=" * 84)
    print(f"FIRE-ROLLOUT TEST — VC model rolls a fired shell {ROLL} steps ({ROLL*STRIDE} frames). {n_events} shell events.")
    print("-" * 84)
    print(f"  Q1 DETECTED/MOVING: model gives the shell slot a real displacement in {100*persist/max(1,n_events):.0f}% of events "
          f"(mean |pred disp| {np.mean(mag_pred):.1f}px)")
    print(f"  Q2 DIRECTION cos(pred , TRUE firing dir):  mean {cp.mean():+.2f}   median {np.median(cp):+.2f}   "
          f">0 (right half-plane) {100*np.mean(cp>0):.0f}%   >0.5 (within 60°) {100*np.mean(cp>0.5):.0f}%")
    print(f"     ceiling cos(MOT-observed , TRUE dir):   mean {cm.mean():+.2f}   median {np.median(cm):+.2f}   "
          f"(what perfect rollout of the detector would score)")
    print("=" * 84)


if __name__ == "__main__":
    run()
