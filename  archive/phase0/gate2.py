"""
GATE 2 — the decisive Stage-2 test (what the persistence-pin FAILED). Breakout ball binding WITHOUT oracle
identity: the learned associator provides temporally-stable slot identities from the proposer's detections; bind
the frozen model at the associator's slot positions; ball-slot→ball R² must approach +1.00 (close the +0.49
association gap). Compared to (a) raw proposer detections via churning mot_to_slots (the +0.49 analog) and (b) the
oracle-identity ceiling (+1.00 from Gate 1).

    python gate2.py
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_P1 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase1")
_P2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2")
sys.path.insert(0, _P1); sys.path.insert(0, _P2)
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from scipy.optimize import linear_sum_assignment
from sim import GAMES, Renderer
from softcolor import render_soft
from proposer import Proposer
from associator import Associator
from train_proposer import _chan, ACTS
from jepa.g2b_brickfield import _load_frozen
from gate1 import _entities_true, dev

HERE = os.path.dirname(os.path.abspath(__file__)); STACK, STRIDE = 4, 3


def _models():
    prop = Proposer(K=8, C=128, in_ch=4).to(dev); prop.load_state_dict(torch.load(HERE + "/proposer.pt", map_location=dev)["model"]); prop.eval()
    assoc = Associator(K=8, e_dim=16).to(dev); assoc.load_state_dict(torch.load(HERE + "/associator.pt", map_location=dev)["model"]); assoc.eval()
    m, _ = _load_frozen(os.path.join(_P1, "jepa", "entity_jepa_phaseB1_motion.pt"), dev); m.eval()
    return prop, assoc, m


@torch.no_grad()
def run(n_eps=14, base=400):
    prop, assoc, m = _models()
    Z = {0: [], 1: []}; P = {0: [], 1: []}; sw = 0; sw_tot = 0          # slot→entity bound vectors; id-switches
    for ep in range(n_eps):
        g = GAMES["breakout"](); g.reset(base + ep); rng = np.random.default_rng(base + ep); acts = ACTS["breakout"]
        soft, gray, trues = [], [], []; Lprev = None
        for t in range(74):
            rgb = render_soft(g, Renderer); ch, Lc = _chan(rgb, Lprev); Lprev = Lc
            soft.append(ch); gray.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0)
            trues.append(_entities_true(g, g.info())); _, _, done = g.step(int(rng.choice(acts)))
            if done:
                g.reset(base + 9000 + t)
        soft = torch.from_numpy(np.array(soft, np.float32)).to(dev); gray = np.array(gray, np.float32)
        kp, pres, e, _ = prop.detect(soft)                              # (T,8,2),(T,8),(T,8,E)
        # associator inference (hard Hungarian) → stable slot positions over time
        slots = assoc.init_slots(kp[0:1], e[0:1]); track = [slots["pos"][0].cpu().numpy()]
        for t in range(1, len(kp)):
            _, slots = assoc.step(slots, kp[t:t + 1], e[t:t + 1], hard=True); track.append(slots["pos"][0].cpu().numpy())
        track = np.array(track)                                          # (T,8,2) in [-1,1]
        # bind frozen model at the associator's slot positions; collect the ball/paddle's ASSOCIATOR slot + count
        # ID-SWITCHES (the churn metric the persistence-pin failed): does the entity's slot-index change frame-frame?
        prev_slot = {0: None, 1: None}
        for t in range(STACK, len(gray) - 1):
            if len(trues[t]) < 2:
                continue
            stk = np.stack([gray[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            sp = (track[t] + 1) / 2 * 84
            ent_slot = []                                               # the associator slot tracking ball, paddle
            for ent_i, (nm, tx, ty) in enumerate(trues[t][:2]):
                s = int(np.argmin(np.hypot(sp[:, 0] - tx, sp[:, 1] - ty)))
                ent_slot.append(s)
                if prev_slot[ent_i] is not None:
                    sw += int(s != prev_slot[ent_i]); sw_tot += 1
                prev_slot[ent_i] = s
            pos2 = track[t][ent_slot]                                   # (2,2) the 2 entity-tracking slot positions
            zt = m.bind_cond(torch.from_numpy(stk).float()[None].to(dev), torch.from_numpy(pos2[None]).float().to(dev))[0].cpu().numpy()
            for ent_i, (nm, tx, ty) in enumerate(trues[t][:2]):
                Z[ent_i].append(zt[ent_i]); P[ent_i].append([tx, ty])
    print("=" * 80); print(f"GATE 2 — Breakout ball binding WITHOUT oracle identity (learned associator)"); print("-" * 80)
    names = {0: "ball", 1: "paddle"}
    for ei in [0, 1]:
        if len(Z[ei]) < 30:
            continue
        X = np.array(Z[ei]); Y = np.array(P[ei]); c = int(0.7 * len(X))
        rx = r2_score(Y[c:, 0], Ridge(10.).fit(X[:c], Y[:c, 0]).predict(X[c:])) if Y[:, 0].std() > 1 else float("nan")
        ry = r2_score(Y[c:, 1], Ridge(10.).fit(X[:c], Y[:c, 1]).predict(X[c:])) if Y[:, 1].std() > 1 else float("nan")
        print(f"  {names[ei]:>7}: associator-slot→pos  Rx {rx:+.2f}  Ry {ry:+.2f}")
    print(f"  ID-SWITCH rate (the churn metric the persistence-pin failed): {100*sw/max(sw_tot,1):.0f}%")
    print("-" * 80)
    print("  GATE 2 target: ball R² → +1.00 (vs persistence-pin +0.49) AND low ID-switch. w_p/w_e:",
          f"{assoc.log_wp.exp().item():.1f}/{assoc.log_we.exp().item():.2f}")
    print("=" * 80)


if __name__ == "__main__":
    run()
