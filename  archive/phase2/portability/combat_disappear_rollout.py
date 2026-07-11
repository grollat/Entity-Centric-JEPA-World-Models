"""
Slot DISAPPEARANCE by ROLLOUT — read presence from the slot-attention competition, NOT a head. The build-11
presence_head (MLP(slot)) was removed: it was strictly dominated by the decoder's competitive softmax masks. A
slot's MASK MASS (how many pixels it wins) is an intrinsic presence signal — a slot explaining no pixels has ~0
mass. We roll the UNIFIED model (entity_jepa_combat_vc_ori.pt) and ask whether the rolled SHELL slot's mask mass
drops when it truly disappears (MOT presence 1→0), and whether it drops the RIGHT slot.

HONEST CEILING (banked): both readouts are only modest (~68% right-slot) because the real limit is the PREDICTOR —
disappearance is FIELD-dependent (a shell vanishes at a WALL / on a tank) and the rolled slot can't anticipate the
collision without the wall field in the predictor. That field coupling was already built in PHASE 1 (Breakout
bricks: gated field coupling + occupancy read, ball×brick = brick_destroy); the Combat lever is to REUSE it, not a
new classifier.

    python -m portability.combat_disappear_rollout
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from sklearn.metrics import average_precision_score
import portability.combat_episodes as ce
import portability.combat_orientation_state as cos
from portability.combat_vc import mot_to_slots, NS
from portability.combat_blob_mot import BlobMOT
from portability.combat_vc_ori import _model, CKPT
from portability.combat_core import STACK, STRIDE

dev = cos.get_device(); W, H = 200.0, 240.0; ROLL = 5


@torch.no_grad()
def run(n_eps=120, base=21000):
    m = _model(dev); m.load_state_dict(torch.load(CKPT, map_location=dev)["model"]); m.eval()
    mot = BlobMOT(max_tracks=NS)
    y, mass_score = [], []                                    # decoder mask-mass (slot-attention presence)
    right_hit, right_tot = 0, 0
    for ep in range(n_eps):
        f, tanks, head, a, shells = ce.episode(base + ep, policy="aim")
        if len(f) < STACK + ROLL * STRIDE + 2:
            continue
        fr = f.astype(np.float32) / 255.0; pos, pres = mot_to_slots(mot.track(f), ns=NS)
        is_shell = np.zeros((len(f), NS), bool)
        for t in range(len(f)):
            for s in range(NS):
                if pres[t, s] < 0.5:
                    continue
                sx, sy = (pos[t, s, 0] + 1) / 2 * W, (pos[t, s, 1] + 1) / 2 * H
                dt = min(np.hypot(sx - tanks[t, e, 0], sy - tanks[t, e, 1]) for e in range(2))
                ds = min([np.hypot(sx - x, sy - y) for x, y, *_ in shells[t]], default=1e9)
                is_shell[t, s] = ds < dt
        Z = {}
        for t in range(STACK, len(f) - 1):
            stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            Z[t] = m.bind_cond(torch.from_numpy(stk).float()[None].to(dev), torch.from_numpy(pos[t]).float()[None].to(dev),
                               present=torch.from_numpy(pres[t]).float()[None].to(dev))[0].cpu().numpy()
        for t in range(STACK + 1, len(f) - 1 - ROLL * STRIDE):
            win = [torch.from_numpy(Z[t - 1]).float()[None].to(dev), torch.from_numpy(Z[t]).float()[None].to(dev)]
            minmass = np.full(NS, 1e9)
            for i in range(ROLL):
                out = m.predictor(torch.stack(win, 1), torch.tensor([int(a[min(t + i, len(a) - 1)])]).to(dev), present=None)[0].cpu().numpy()
                zhat = win[-1][0].cpu().numpy() + out; zt = torch.from_numpy(zhat).float()[None].to(dev); win = [win[1], zt]
                masks = m.decoder(zt)[1][0, :, 0]                              # (K,H,W) competitive softmax-over-slots
                minmass = np.minimum(minmass, masks.sum((-1, -2)).cpu().numpy())
            tt = min(t + ROLL * STRIDE, len(pres) - 1)
            for s in range(NS):
                if pres[t, s] > 0.5 and is_shell[t, s]:
                    y.append(int(pres[tt, s] < 0.5)); mass_score.append(-minmass[s])
            dis = [s for s in range(NS) if pres[t, s] > 0.5 and is_shell[t, s] and pres[tt, s] < 0.5]
            present_sh = [s for s in range(NS) if pres[t, s] > 0.5 and is_shell[t, s]]
            if dis and len(present_sh) >= 2:
                right_tot += 1
                right_hit += int(present_sh[int(np.argmin([minmass[s] for s in present_sh]))] in dis)
    y, mass_score = np.array(y), np.array(mass_score)
    ap = average_precision_score(y, mass_score) if y.sum() > 2 else np.nan
    print("=" * 82)
    print(f"SLOT-DISAPPEARANCE by ROLLOUT (decoder mask mass = slot-attention presence; NO head) — "
          f"{len(y)} shell points, {int(y.sum())} true disappearances (base {y.mean():.2f})")
    print(f"  predicts disappearance: AP {ap:+.2f}   right-disappearing-slot {100*right_hit/max(1,right_tot):.0f}% (chance 50%)")
    print(f"  (ceiling is the PREDICTOR, not the readout — needs the phase-1 field coupling for wall/hit despawn)")
    print("=" * 82)


if __name__ == "__main__":
    run()
