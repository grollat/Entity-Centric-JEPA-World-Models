"""
Step 0 — measure the Markov order of the slot-state latent → pick the V-state window k. Fit a 1-step next-latent
predictor from a w-frame window (w∈{1,2,3,4}) and find where prediction error PLATEAUS. Dynamics-Markov order =
value-Markov order (V is a function of the rolled-out dynamics), so this is the right proxy — no separate test.
Bind at TRUE positions to isolate the REPRESENTATION's order from perception noise. Per game (Pong, Combat).
We already know w=1 is insufficient (velocity is a slot DIFFERENCE → ≥2nd-order by design); find the plateau.

    python step0_markov.py
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_P1 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase1")
_P2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2")
_P0 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase0")
sys.path.insert(0, _P1); sys.path.insert(0, _P2); sys.path.insert(0, _P0)
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sim import PongCore, PongConfig, Renderer
from sim.combat import CombatCore, CombatConfig
from gate1 import _pong_model, dev
from portability.combat_vc_ori import _model as combat_model, CKPT as COMBAT_CKPT
from portability.combat_vc import NS
from data_audit import pong_episode, combat_episode, PONG_CFG, PONG_NOISE, COMBAT_AIM_NOISE
from sim.core import NOOP, UP, DOWN, FIRE, LEFT, RIGHT
STACK, STRIDE = 4, 3


def _stack(grays, t):
    return np.stack([grays[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])


@torch.no_grad()
def pong_latents(seed):
    """re-play a balanced Pong episode, bind the pong model z at TRUE entity positions → z-sequence (T, 3*32)."""
    g = PongCore(PongConfig(**PONG_CFG)); g.reset(seed); rng = np.random.default_rng(seed)
    m = pong_latents.m; grays = []; pos = []
    for t in range(220):
        grays.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0)
        P = np.array([[g.bx, g.by], [g.my_x, g.my_y], [g.opp_x, g.opp_y]], np.float32)
        pos.append(np.stack([P[:, 0] / g.width * 2 - 1, P[:, 1] / g.height * 2 - 1], -1))
        a = (UP if g.by < g.my_y else DOWN) if rng.random() > PONG_NOISE else int(rng.choice([NOOP, UP, DOWN]))
        _, _, done = g.step(a)
        if done:
            break
    Z = []
    for t in range(STACK, len(grays)):
        stk = torch.from_numpy(_stack(grays, t)).float()[None].to(dev)
        Z.append(m.bind_cond(stk, torch.from_numpy(pos[t][None]).float().to(dev))[0].cpu().numpy().reshape(-1))
    return np.array(Z)


@torch.no_grad()
def combat_latents(seed):
    """re-play a balanced Combat episode, bind VC z at the 2 TRUE tank positions → z-sequence (T, 2*32)."""
    g = CombatCore(CombatConfig(opp_fire_every=18, opp_fire_cone=0.25)); g.reset(seed); rng = np.random.default_rng(seed)
    m = combat_latents.m; W, H = g.width, g.height; grays = []; pos = []; TURN = 0.196; bl = False; pv = (g.px, g.py)
    for t in range(220):
        grays.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0)
        P = np.zeros((NS, 2), np.float32)
        P[0] = [g.px / W * 2 - 1, g.py / H * 2 - 1]; P[1] = [g.ex / W * 2 - 1, g.ey / H * 2 - 1]
        pos.append(P)
        err = (np.arctan2(g.ey - g.py, g.ex - g.px) - g.pth + np.pi) % (2 * np.pi) - np.pi + rng.normal(0, COMBAT_AIM_NOISE)
        a = LEFT if (bl and abs(err) < 0.6 * TURN) else (RIGHT if err > 0 else LEFT) if abs(err) > 0.6 * TURN else FIRE if g.pcool <= 0 else UP if np.hypot(g.ex - g.px, g.ey - g.py) > 45 else NOOP
        g.step(int(a)); bl = (a == UP and (g.px, g.py) == pv); pv = (g.px, g.py)
    Z = []
    for t in range(STACK, len(grays)):
        stk = torch.from_numpy(_stack(grays, t)).float()[None].to(dev)
        z = m.bind_cond(stk, torch.from_numpy(pos[t][None]).float().to(dev), present=torch.ones(1, NS).to(dev))[0].cpu().numpy()
        Z.append(z[:2].reshape(-1))                                   # 2 tanks
    return np.array(Z)


def markov(name, latfn, n_eps=24, base=70000):
    seqs = [latfn(base + i) for i in range(n_eps)]
    print(f"\n=== {name}: 1-step next-latent error vs window w ===")
    prev = None
    for w in (1, 2, 3, 4):
        X, Y = [], []
        for Z in seqs:
            for t in range(w - 1, len(Z) - 1):
                X.append(np.concatenate([Z[t - j] for j in range(w)][::-1])); Y.append(Z[t + 1])
        X, Y = np.array(X), np.array(Y); c = int(0.7 * len(X))
        pred = Ridge(10.).fit(X[:c], Y[:c]).predict(X[c:])
        r2 = r2_score(Y[c:], pred, multioutput="variance_weighted")
        mse = np.mean((pred - Y[c:]) ** 2)
        drop = "" if prev is None else f"  (Δerr {100*(prev-mse)/prev:+.0f}%)"
        print(f"  w={w}: next-latent R² {r2:+.3f}  MSE {mse:.4f}{drop}")
        prev = mse
    print(f"  → pick k = smallest w past which error plateaus")


if __name__ == "__main__":
    pong_latents.m = _pong_model()
    combat_latents.m = combat_model(dev); combat_latents.m.load_state_dict(torch.load(COMBAT_CKPT, map_location=dev)["model"]); combat_latents.m.eval()
    markov("PONG", pong_latents)
    markov("COMBAT", combat_latents)
