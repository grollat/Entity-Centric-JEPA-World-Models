"""
Drive the controller's fovea from the LEARNED attention (M4) instead of the geometric rule, and bench it.

extract_fovea: read the attention over candidates → the highest-attention ALIEN = shoot target, the highest-
attention BOMB = threat. The controller then dodges the foveated bomb and aims+leads the foveated alien — same
action mechanics as the geometric controller, but the TARGET SELECTION is now learned (trained only on win/lose).
If the learned fovea is good, win-rate matches the geometric controller; the foveated-threat agreement with the
actually-lethal bomb measures the learned mis-focus rate.
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import GAMES
from sim.core import NOOP, FIRE, LEFT, RIGHT
import si_attention as A
import si_control as ctrl
from si_control import _safe, _lane


def _load():
    m = A.AttnValue().to(A.dev); m.load_state_dict(torch.load(A.CKPT, map_location=A.dev)["model"]); m.eval(); return m


@torch.no_grad()
def extract_fovea(m, g):
    """LEARNED fovea: highest-attention alien (target) and bomb (threat). No geometric targeting rule."""
    f, meta = A.featurize(g)
    if len(meta) == 0:
        return None, None
    Fp, mask = A._pad(f)
    _, w = m(torch.tensor(Fp[None]).to(A.dev), torch.tensor(mask[None]).to(A.dev),
             torch.tensor(A.gist(g)[None]).to(A.dev), return_attn=True)
    rel = w[0].sum(0).cpu().numpy()                              # attention mass per candidate (summed over heads)
    target = threat = None; tb = hb = -1.0
    for i, (x, y, nm) in enumerate(meta):
        if nm == "alien" and rel[i] > tb:
            tb = rel[i]; target = (x, y)
        if nm == "bomb" and rel[i] > hb:
            hb = rel[i]; threat = (x, y)
    return target, threat


def learned_action(m, g, tau_fire=5.0):
    cfg = g.cfg; target, threat = extract_fovea(m, g)
    # SURVIVAL: dodge the FOVEATED threat if it is about to reach my column
    if threat is not None:
        tx, ty = threat; tti = (cfg.ship_y - ty) / cfg.bomb_speed
        if 0 <= tti <= 24 and abs(tx - g.px) < cfg.ship_w / 2 + 3:
            tb = [type("B", (), {"x": tx, "y": ty})()]           # dodge w.r.t. the foveated bomb only (fovea is load-bearing)
            for d in np.arange(cfg.ship_speed, 120, cfg.ship_speed):
                if g.px - d > cfg.ship_w / 2 and _safe(g, g.px - d, tb):
                    return LEFT
                if g.px + d < cfg.width - cfg.ship_w / 2 and _safe(g, g.px + d, tb):
                    return RIGHT
            return NOOP
    # AIM+LEAD at the FOVEATED target alien
    if target is None:
        return NOOP
    tx, ty = target; al = [e for e in g.info()["entities"] if e.name == "alien"]
    flight = max(0.0, (cfg.ship_y - ty) / cfg.bullet_speed)
    depl = 1.0 - len(al) / (cfg.rows * cfg.cols)
    vx = cfg.base_speed * (1.0 + cfg.speedup * depl) * g.dir
    intercept = float(np.clip(tx + vx * flight, cfg.ship_w / 2, cfg.width - cfg.ship_w / 2))
    err = intercept - g.px
    if abs(err) > tau_fire:
        return RIGHT if err > 0 else LEFT
    if g.bullet is None and _lane(g.px):
        return FIRE
    return NOOP


def bench(m, policy, n=40, base=80000):
    w = sc = gh = 0
    for ep in range(n):
        g = GAMES["space_invaders"](); g.reset(base + ep); rng = np.random.default_rng(base + ep)
        for t in range(2400):
            a = learned_action(m, g) if policy == "learned" else (
                ctrl.optimistic_action(g) if policy == "geometric" else int(rng.choice([LEFT, RIGHT, FIRE, NOOP])))
            _, _, done = g.step(int(a))
            if done:
                break
        w += g.alive.sum() == 0; sc += g.score_me; gh += g.lives <= 0
    print(f"  {policy:10s}: WON {100*w/n:3.0f}% ({w}/{n})  mean-score {sc/n:4.1f}/24  got-hit {100*gh/n:3.0f}%")
    return w / n


def run():
    m = _load()
    print("=" * 70); print("LEARNED-attention fovea vs geometric (40 games)"); print("-" * 70)
    bench(m, "random"); bench(m, "geometric"); bench(m, "learned")


if __name__ == "__main__":
    run()
