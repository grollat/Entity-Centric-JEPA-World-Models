"""
GATE 2 BREADTH — the tests that decide whether the single-mover +0.99 GENERALIZES (treated as decisive, not
formalities):
  (A) PONG DECORRELATED SEPARATION — opponent random-walks (removes the opp-tracks-ball confound); per-entity
      specialization gap (diag − best off-diag) ≥ +0.30 on all 3 (ball/paddle/opponent). The confound-robust test.
  (B) COMBAT SHELLS STAY BOUND — variable-count births/deaths (shells spawn/despawn) the associator must handle;
      shell position R² ≈ +0.89 (the actual point of learning association over a fixed tracker).
  (C) COMBAT TANK-CROSSING ID-SWITCH — identical-object crossings (the wall that motivated the build); associator
      ID-switch rate through crossings vs blob-MOT's 35–66%.

    python gate2_breadth.py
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
from sim import GAMES, Renderer, PongCore, PongConfig, NOOP, UP, DOWN, FIRE, LEFT, RIGHT
from softcolor import render_soft
from proposer import Proposer
from associator import Associator
from train_proposer import _chan, ACTS
from gate1 import _pong_model, _entities_true, dev
from portability.combat_vc_ori import _model as combat_model, CKPT as COMBAT_CKPT
import portability.combat_episodes as ce
from portability.combat_vc import NS
STACK, STRIDE = 4, 3; HERE = os.path.dirname(os.path.abspath(__file__))


def _load():
    prop = Proposer(K=8, C=128, in_ch=4).to(dev); prop.load_state_dict(torch.load(HERE + "/proposer.pt", map_location=dev)["model"]); prop.eval()
    assoc = Associator(K=8, e_dim=16).to(dev); assoc.load_state_dict(torch.load(HERE + "/associator.pt", map_location=dev)["model"]); assoc.eval()
    return prop, assoc


@torch.no_grad()
def _tracks(prop, assoc, soft):
    kp, pres, e, _ = prop.detect(torch.from_numpy(np.array(soft, np.float32)).to(dev))
    slots = assoc.init_slots(kp[0:1], e[0:1]); tr = [slots["pos"][0].cpu().numpy()]
    for t in range(1, len(kp)):
        _, slots = assoc.step(slots, kp[t:t + 1], e[t:t + 1], hard=True); tr.append(slots["pos"][0].cpu().numpy())
    return np.array(tr)                                                  # (T,8,2) [-1,1]


def _r2y(X, y):
    if np.std(y) < 1:
        return float("nan")
    c = int(0.7 * len(X)); return r2_score(y[c:], Ridge(10.).fit(X[:c], y[:c]).predict(X[c:]))


@torch.no_grad()
def pong_separation(prop, assoc, m, n_eps=14, base=1300):
    names = ["ball", "paddle", "opponent"]; Z = {n: [] for n in names}; TY = {n: {nn: [] for nn in names} for n in names}
    for ep in range(n_eps):
        g = PongCore(PongConfig(opp_policy="random")); g.reset(base + ep); rng = np.random.default_rng(base + ep)
        soft, gray, trues = [], [], []; Lprev = None
        for t in range(74):
            rgb = render_soft(g, Renderer); ch, Lc = _chan(rgb, Lprev); Lprev = Lc
            soft.append(ch); gray.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0)
            trues.append(_entities_true(g, g.info())); g.step(int(rng.choice([NOOP, UP, DOWN])))
        track = _tracks(prop, assoc, soft); gray = np.array(gray, np.float32)
        for t in range(STACK, len(gray) - 1):
            tr = {nm: (tx, ty) for nm, tx, ty in trues[t]}
            if len(tr) < 3:
                continue
            sp = (track[t] + 1) / 2 * 84
            ent_slot = [int(np.argmin(np.hypot(sp[:, 0] - tr[n][0], sp[:, 1] - tr[n][1]))) for n in names]
            stk = np.stack([gray[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            zt = m.bind_cond(torch.from_numpy(stk).float()[None].to(dev),
                             torch.from_numpy(track[t][ent_slot][None]).float().to(dev))[0].cpu().numpy()
            for i, n in enumerate(names):
                Z[n].append(zt[i])
                for nn in names:
                    TY[n][nn].append(tr[nn][1])
    print("(A) PONG DECORRELATED SEPARATION (slot→entity y-R²; gap = diag − best off-diag):")
    ok = True
    for n in names:
        X = np.array(Z[n]); diag = _r2y(X, np.array(TY[n][n]))
        offs = [_r2y(X, np.array(TY[n][nn])) for nn in names if nn != n]
        gap = diag - max(o for o in offs if not np.isnan(o))
        print(f"    {n:>9}: diag {diag:+.2f}  gap {gap:+.2f}  → {'SEPARATED' if gap >= 0.30 else 'ENTANGLED'}")
        ok = ok and gap >= 0.30
    print(f"  → all three gaps ≥ +0.30 (decorrelated)? {'YES' if ok else 'NO'}")


@torch.no_grad()
def combat_shells_and_crossing(prop, assoc, vc, n_eps=20, base=80000):
    W, H = 200.0, 240.0
    Zsh, Psh = [], []; Ztk, Ptk = [], []; sw = swt = 0
    for ep in range(n_eps):
        f, tanks, head, a, shells = ce.episode(base + ep, policy="aim")
        if len(f) < STACK + 4:
            continue
        # re-simulate the SAME episode (seed+actions) for soft-colour frames (the proposer's input)
        g = GAMES["combat"](); g.reset(base + ep); soft = []; Lprev = None
        for t in range(len(a)):
            rgb = render_soft(g, Renderer); ch, Lc = _chan(rgb, Lprev); Lprev = Lc; soft.append(ch); g.step(int(a[t]))
        track = _tracks(prop, assoc, soft); fr = f.astype(np.float32) / 255.0
        prev = None
        for t in range(STACK, min(len(f), len(track)) - 1):
            sp = (track[t] + 1) / 2
            pos7 = np.clip(track[t][:NS] * 1.0, -1, 1)
            stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            pres7 = np.ones((NS,), np.float32)
            zt = vc.bind_cond(torch.from_numpy(stk).float()[None].to(dev), torch.from_numpy(pos7[None]).float().to(dev),
                              present=torch.from_numpy(pres7[None]).to(dev))[0].cpu().numpy()
            spx = (track[t][:NS] + 1) / 2 * np.array([W, H])
            for sh in (shells[t] if t < len(shells) else []):
                sx, sy = sh[0], sh[1]
                s = int(np.argmin(np.hypot(spx[:, 0] - sx, spx[:, 1] - sy)))
                if np.hypot(spx[s, 0] - sx, spx[s, 1] - sy) < 12:
                    Zsh.append(zt[s]); Psh.append([sx, sy])
            tslot = [int(np.argmin(np.hypot(spx[:, 0] - tanks[t, e, 0], spx[:, 1] - tanks[t, e, 1]))) for e in range(2)]
            for e in range(2):
                Ztk.append(zt[tslot[e]]); Ptk.append(tanks[t, e, :2])
            # crossing id-switch: when the 2 tanks are close, does the tank→slot assignment swap?
            if np.hypot(*(tanks[t, 0, :2] - tanks[t, 1, :2])) < 14 and prev is not None:
                sw += int(tslot[0] != prev[0] or tslot[1] != prev[1]); swt += 1
            prev = tslot
    def r2(Z, P):
        Z, P = np.array(Z), np.array(P); c = int(0.7 * len(Z))
        return r2_score(P[c:], Ridge(10.).fit(Z[:c], P[:c]).predict(Z[c:]), multioutput="variance_weighted")
    print("(B) COMBAT variable-count binding (associator tracks → VC model):")
    print(f"    SHELL position R² {r2(Zsh, Psh) if len(Zsh)>30 else float('nan'):+.2f} (target ≈+0.89)   "
          f"tank R² {r2(Ztk, Ptk):+.2f}   ({len(Zsh)} shell reads)")
    print(f"(C) COMBAT tank-crossing ID-SWITCH: {100*sw/max(swt,1):.0f}%  ({swt} crossing frames)  (blob-MOT 35–66%)")


@torch.no_grad()
def combat_crossing(prop, assoc, n_eps=30, base=85000, thr=16.0):
    """tank-crossing ID-switch on ROAMING tanks (they actually cross, unlike the aim duel). At frames where the 2
    true tanks are within `thr`, does the tank→associator-slot assignment SWAP? (the identical-object wall)."""
    from sim.combat import CombatCore, CombatConfig
    W, H = 200.0, 240.0; sw = swt = ncross = 0
    for ep in range(n_eps):
        f, tanks, head, a, _ = ce.episode(base + ep, decorrelate=True)   # independent wandering enemy → crossings
        g = CombatCore(CombatConfig(opp_independent=True)); g.reset(base + ep); soft = []; Lprev = None
        for t in range(len(a)):
            rgb = render_soft(g, Renderer); ch, Lc = _chan(rgb, Lprev); Lprev = Lc; soft.append(ch); g.step(int(a[t]))
        track = _tracks(prop, assoc, soft); prev = None
        for t in range(STACK, min(len(f), len(track)) - 1):
            spx = (track[t][:NS] + 1) / 2 * np.array([W, H])
            tslot = [int(np.argmin(np.hypot(spx[:, 0] - tanks[t, e, 0], spx[:, 1] - tanks[t, e, 1]))) for e in range(2)]
            if np.hypot(*(tanks[t, 0, :2] - tanks[t, 1, :2])) < thr:
                ncross += 1
                if prev is not None:
                    sw += int(tslot[0] != prev[0] or tslot[1] != prev[1]); swt += 1
            prev = tslot
    print(f"(C) COMBAT tank-crossing ID-SWITCH: {100*sw/max(swt,1):.0f}%  ({swt} crossing-frame transitions, "
          f"{ncross} close-frames)  (blob-MOT 35–66%; lower = better)")


def run():
    prop, assoc = _load(); m = _pong_model()
    vc = combat_model(dev); vc.load_state_dict(torch.load(COMBAT_CKPT, map_location=dev)["model"]); vc.eval()
    print("=" * 84); print("GATE 2 BREADTH — decorrelated separation + variable-count shells + crossing ID-switch"); print("-" * 84)
    pong_separation(prop, assoc, m); print("-" * 84)
    combat_shells_and_crossing(prop, assoc, vc); combat_crossing(prop, assoc); print("=" * 84)


if __name__ == "__main__":
    run()
