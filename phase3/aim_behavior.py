"""
Did V learn the BEHAVIOR "orient the barrel toward the opponent"? Measure, over real games, how often the player is
roughly aimed at the enemy (aim-error < 45°/60°) under each controller. If the heading-aware V-MPC (oracle_rollout)
orients toward the enemy far more than random — toward the aim-policy upper bound — then V learned that aiming →
higher win-prob and drives the controller to do it.

    python aim_behavior.py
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
from sim import Renderer
from sim.combat import CombatCore, CombatConfig
from sim.core import NOOP, FIRE, UP, DOWN, LEFT, RIGHT
from portability.combat_vc_ori import _model as combat_model, CKPT as COMBAT_CKPT
from gate1 import dev
from value_model import VHead, _stack, STACK
import combat_value as cv
from heading_fix import oracle_rollout_h, vmpc_h, hv, gen_head_dataset, HEAD_CKPT
ACTS = [NOOP, FIRE, UP, DOWN, LEFT, RIGHT]; TURN = 0.196


def _wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


@torch.no_grad()
def play_measure(m, V, R, seed, policy, depth=12, to=2, max_steps=600):
    g = CombatCore(CombatConfig(opp_fire_every=18, opp_fire_cone=0.25)); g.reset(seed); rng = np.random.default_rng(seed)
    grays = []; zprev = None; ae = []; bl = False; pv = (g.px, g.py)
    for t in range(max_steps):
        grays.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0)
        ae.append(abs(_wrap(np.arctan2(g.ey - g.py, g.ex - g.px) - g.pth)))   # barrel-to-enemy angle (how aimed)
        a = NOOP
        if policy == "random":
            a = int(rng.choice(ACTS))
        elif policy == "aim":
            err = _wrap(np.arctan2(g.ey - g.py, g.ex - g.px) - g.pth)
            a = LEFT if (bl and abs(err) < 0.6 * TURN) else (RIGHT if err > 0 else LEFT) if abs(err) > 0.6 * TURN else FIRE if g.pcool <= 0 else UP if np.hypot(g.ex - g.px, g.ey - g.py) > 45 else NOOP
        elif policy in ("oracle", "vmpc") and len(grays) > STACK:
            posn, pres = cv._slots(g)
            zc = m.bind_cond(torch.from_numpy(_stack(grays, len(grays) - 1)).float()[None].to(dev),
                             torch.from_numpy(posn[None]).float().to(dev), present=torch.from_numpy(pres[None]).float().to(dev))[0].cpu().numpy()
            if zprev is not None:
                a = oracle_rollout_h(m, V, grays, g, zc[:4].reshape(-1), hv(g.pth, g.eth), depth) if policy == "oracle" else vmpc_h(m, V, zprev, zc, pres, g.pth, g.eth, depth)
            zprev = zc
        g.step(int(a)); bl = (a == UP and (g.px, g.py) == pv); pv = (g.px, g.py)
        if max(g.score_me, g.score_opp) >= to:
            break
    return np.array(ae), g.score_me, g.score_opp


def bench(m, V, R, policy, n=12, base=72000):
    AE = []; w = l = 0
    for ep in range(n):
        ae, sm, so = play_measure(m, V, R, base + ep, policy); AE.append(ae); w += sm > so; l += so > sm
    AE = np.concatenate(AE)
    print(f"  {policy:8s}: barrel roughly-toward-enemy  <45° {100*np.mean(AE<np.radians(45)):3.0f}%  <60° {100*np.mean(AE<np.radians(60)):3.0f}%"
          f"   median {np.degrees(np.median(AE)):3.0f}°   (won {w}/{n})")


def run():
    m = combat_model(dev); m.load_state_dict(torch.load(COMBAT_CKPT, map_location=dev)["model"]); m.eval()
    ck = torch.load(HEAD_CKPT, map_location=dev); V = VHead(ck["d_in"]).to(dev); V.load_state_dict(ck["sd"]); V.eval()
    tr = gen_head_dataset(m, 40000, 300, "trainHb2", vary_aim=True)
    R = Ridge(10.).fit(np.concatenate([e["raw"].reshape(-1, 32) for e in tr]), np.concatenate([e["pospx"].reshape(-1, 2) for e in tr]))
    print("=" * 92); print("AIMING BEHAVIOR — how often is the barrel roughly toward the enemy? (did V learn to aim?)"); print("-" * 92)
    bench(m, V, R, "aim")                                              # upper bound (hand-coded auto-aim)
    bench(m, V, R, "oracle")                                           # heading-V + planning, true-sim (the winner)
    bench(m, V, R, "vmpc")                                             # heading-V + planning, world-model (deployable)
    bench(m, V, R, "random")                                           # floor
    print("=" * 92)


if __name__ == "__main__":
    run()
