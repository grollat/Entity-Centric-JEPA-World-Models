"""
Pong episodes for the portability harness: replay the unified-engine PongCore into frames (T,84,84 uint8)
+ EVAL-ONLY true entity state (T,3,[x,y,vx,vy]) + actions (T,). Decorrelated diet: a random/tracking mix
so the ball covers the field (random alone gives short rallies). True state is for probes/calibration ONLY —
never fed to the model.
"""
from __future__ import annotations
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim import PongCore, Renderer, NOOP, FIRE, UP, DOWN

ENT_ORDER = ["ball", "paddle", "opponent"]   # eval bookkeeping only; the model never sees these names


def _policy(kind, seed):
    rng = np.random.default_rng(seed)
    def act(info):
        if kind == "random":
            return int(rng.choice([NOOP, UP, DOWN]))
        ball = next(e for e in info["entities"] if e.name == "ball")
        eff = next(e for e in info["entities"] if e.effector)
        if rng.random() < 0.25:                       # ε-explore to keep the diet decorrelated
            return int(rng.choice([NOOP, UP, DOWN]))
        return DOWN if ball.y > eff.y else (UP if ball.y < eff.y else NOOP)
    return act


def episode(seed, kind="mix", max_steps=600):
    g = PongCore(); g.reset(seed); r = Renderer(g, 84, 84, grayscale=True)
    kind = ("tracking" if seed % 2 else "random") if kind == "mix" else kind
    pol = _policy(kind, seed)
    frames, ents, acts = [], [], []
    info = g.info()
    for _ in range(max_steps):
        a = pol(info); frames.append(r.render().copy())
        ent = {e.name: e for e in info["entities"]}
        ents.append([[ent[n].x, ent[n].y, ent[n].vx, ent[n].vy] for n in ENT_ORDER])
        info, _, done = g.step(a); acts.append(a)
        if done:
            break
    return (np.array(frames, np.uint8), np.array(ents, np.float32), np.array(acts, np.int64))


def load_episodes(n_eps, base_seed=0, kind="mix", max_steps=600):
    return [episode(base_seed + i, kind, max_steps) for i in range(n_eps)]


if __name__ == "__main__":
    eps = load_episodes(4, kind="mix", max_steps=300)
    f, e, a = eps[0]
    print(f"{len(eps)} eps; ep0 frames {f.shape} ents {e.shape} acts {a.shape}")
    print("entity order:", ENT_ORDER, "| frame vals:", sorted(np.unique(f[100]).tolist()))
