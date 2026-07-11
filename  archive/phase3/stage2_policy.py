"""
STAGE 2 — learned optimistic act-policy (the deployable "the model plays" result). Stage 1 proved an optimistic,
closed-loop, act-biased rule wins (~9/12) on the imprecise setting. Now amortize that into a LEARNED reactive policy
π(a | learned-slot-state, a_prev) that reads the LEARNED representation (heading-aware VC slot-state) and acts —
fast, no per-step rollout. Trained by distilling the Stage-1 optimistic controller (behavior cloning); act-bias +
commitment are inherited from the teacher, NO laziness. Closed-loop: re-decide every frame from the observed state.

GATE 2: the learned policy on the LEARNED slot-state wins, closing the deployable gap the open-loop MPC could not.
Anchors: oracle_both 10/12 · optimistic(Stage1) ~9/12 · vmpc 0/12 · random 2/12.

    python stage2_policy.py
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
import torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_P1 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase1")
_P2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2")
_P0 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase0")
sys.path.insert(0, _P1); sys.path.insert(0, _P2); sys.path.insert(0, _P0)
from sim import Renderer
from sim.combat import CombatCore, CombatConfig
from sim.core import NOOP, FIRE, UP, DOWN, LEFT, RIGHT
from portability.combat_vc_ori import _model as combat_model, CKPT as COMBAT_CKPT
from gate1 import dev
from value_model import _stack, STACK
import combat_value as cv
from heading_fix import hv
from optimistic_ctrl import optimistic_action
ACTS = [NOOP, FIRE, UP, DOWN, LEFT, RIGHT]; AIDX = {a: i for i, a in enumerate(ACTS)}; HERE = os.path.dirname(os.path.abspath(__file__))
POL_CKPT = os.path.join(HERE, "combat_policy.pt")


def _state(zc, g, prev_a):
    """learned slot-state: 4-slot VC latent + full heading (player,enemy) + prev-action one-hot."""
    oh = np.zeros(len(ACTS), np.float32); oh[AIDX[prev_a]] = 1.0
    return np.concatenate([zc[:4].reshape(-1), hv(g.pth, g.eth), oh]).astype(np.float32)


class Policy(nn.Module):
    def __init__(self, d_in, h=160):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, len(ACTS)))

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def gen_distill(m, seed, tau=0.25, to=2, max_steps=600):
    """play the Stage-1 optimistic TEACHER; record (learned-slot-state, teacher action) per frame."""
    g = CombatCore(CombatConfig(opp_fire_every=18, opp_fire_cone=0.25)); g.reset(seed)
    grays = []; X = []; Yc = []; prev_a = NOOP
    for t in range(max_steps):
        grays.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0)
        posn, pres = cv._slots(g); a = optimistic_action(g, tau)       # teacher decides from observed state
        if len(grays) > STACK:
            zc = m.bind_cond(torch.from_numpy(_stack(grays, len(grays) - 1)).float()[None].to(dev),
                             torch.from_numpy(posn[None]).float().to(dev), present=torch.from_numpy(pres[None]).float().to(dev))[0].cpu().numpy()
            X.append(_state(zc, g, prev_a)); Yc.append(AIDX[a])         # state → teacher action
        prev_a = a; g.step(int(a))
        if max(g.score_me, g.score_opp) >= to:
            break
    return X, Yc


def _fit(pi, X, Y, epochs=30):
    cnt = np.bincount(Y.cpu().numpy(), minlength=len(ACTS)).astype(np.float32)
    cw = torch.tensor((cnt.sum() / (len(ACTS) * np.clip(cnt, 1, None))) ** 0.7).float().to(dev)   # upweight rare (FIRE)
    opt = torch.optim.Adam(pi.parameters(), 1e-3, weight_decay=1e-4); ce = nn.CrossEntropyLoss(weight=cw)
    idx = np.arange(len(X))
    for e in range(epochs):
        np.random.shuffle(idx)
        for i in range(0, len(X), 2048):
            b = idx[i:i + 2048]; opt.zero_grad(); ce(pi(X[b]), Y[b]).backward(); opt.step()
    return cw


@torch.no_grad()
def dagger_relabel(m, pi, seed, to=2, max_steps=600):
    """roll out the LEARNED policy (it drives); record (its state, the TEACHER's action at that state) — DAgger."""
    g = CombatCore(CombatConfig(opp_fire_every=18, opp_fire_cone=0.25)); g.reset(seed)
    grays = []; X = []; Y = []; prev_a = NOOP
    for t in range(max_steps):
        grays.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0); a = NOOP
        if len(grays) > STACK:
            posn, pres = cv._slots(g)
            zc = m.bind_cond(torch.from_numpy(_stack(grays, len(grays) - 1)).float()[None].to(dev),
                             torch.from_numpy(posn[None]).float().to(dev), present=torch.from_numpy(pres[None]).float().to(dev))[0].cpu().numpy()
            X.append(_state(zc, g, prev_a)); Y.append(AIDX[optimistic_action(g, 0.25)])   # teacher label on policy's state
            a = ACTS[int(pi(torch.from_numpy(X[-1])[None].to(dev)).argmax(-1).item())]      # policy drives
        prev_a = a; g.step(int(a))
        if max(g.score_me, g.score_opp) >= to:
            break
    return X, Y


def train_policy(m, n=60, base=40000, dagger_iters=3):
    X, Y = [], []
    for ep in range(n):
        x, y = gen_distill(m, base + ep); X += x; Y += y
    Xt = torch.tensor(np.array(X)).to(dev); Yt = torch.tensor(np.array(Y)).to(dev)
    pi = Policy(Xt.shape[1]).to(dev); _fit(pi, Xt, Yt)
    for di in range(dagger_iters):                                     # DAgger: aggregate teacher labels on policy states
        nx, ny = [], []
        for ep in range(20):
            x, y = dagger_relabel(m, pi, 50000 + di * 20 + ep); nx += x; ny += y
        X += nx; Y += ny; Xt = torch.tensor(np.array(X)).to(dev); Yt = torch.tensor(np.array(Y)).to(dev)
        _fit(pi, Xt, Yt)
        print(f"  DAgger {di+1}: +{len(nx)} relabeled, total {len(X)}; FIRE share {100*np.mean(np.array(Y)==AIDX[FIRE]):.1f}%", flush=True)
    print(f"  distilled+DAgger: {len(X)} (state,action) pairs", flush=True)
    torch.save({"sd": pi.state_dict(), "d_in": Xt.shape[1]}, POL_CKPT)
    return pi


@torch.no_grad()
def play_policy(m, pi, seed, to=2, max_steps=600):
    """the LEARNED policy plays — reads the learned slot-state, picks the action, re-decides every frame."""
    g = CombatCore(CombatConfig(opp_fire_every=18, opp_fire_cone=0.25)); g.reset(seed)
    grays = []; prev_a = NOOP; fires = 0
    for t in range(max_steps):
        grays.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0)
        a = NOOP
        if len(grays) > STACK:
            posn, pres = cv._slots(g)
            zc = m.bind_cond(torch.from_numpy(_stack(grays, len(grays) - 1)).float()[None].to(dev),
                             torch.from_numpy(posn[None]).float().to(dev), present=torch.from_numpy(pres[None]).float().to(dev))[0].cpu().numpy()
            a = ACTS[int(pi(torch.from_numpy(_state(zc, g, prev_a))[None].to(dev)).argmax(-1).item())]
        prev_a = a; fires += int(a == FIRE); g.step(int(a))
        if max(g.score_me, g.score_opp) >= to:
            break
    return g.score_me, g.score_opp, fires, t + 1


def run():
    m = combat_model(dev); m.load_state_dict(torch.load(COMBAT_CKPT, map_location=dev)["model"]); m.eval()
    print("=" * 90); print("STAGE 2 — learned optimistic policy on the LEARNED slot-state (deployable 'the model plays')"); print("-" * 90)
    pi = train_policy(m)
    w = l = d = mh = gh = tf = ts = 0; n = 24
    for ep in range(n):
        sm, so, fires, steps = play_policy(m, pi, 70000 + ep)
        w += sm > so; l += so > sm; d += sm == so; mh += sm; gh += so; tf += fires; ts += steps
    print(f"  GATE 2 — learned policy: WON {w}/{n}  LOST {l}  DREW {d}   fires {100*tf/max(ts,1):.0f}%  got-hit {gh}  per-shot-hit {100*mh/max(tf,1):.0f}%")
    print("  anchors: oracle_both 10/12 · optimistic(Stage1) ~9/12 · vmpc 0/12 · random 2/12")
    print("=" * 90)


if __name__ == "__main__":
    run()
