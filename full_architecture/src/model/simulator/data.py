"""
Game-agnostic data generation for the unified engine. Because every game is deterministic, the canonical
record is just (game, seed, action-trace); frames + privileged state regenerate on replay. One pipeline,
any game — which is the property Part B leans on (train the recipe on Pong with the SAME loaders).

CLI:
    python -m sim.data --game pong     --episodes 200 --out data/pong
    python -m sim.data --game breakout --episodes 200 --out data/breakout

Outputs per run:
    <out>/records.npz       — game, seeds, action traces, policy (tiny; the source of truth)
    <out>/transitions.npz   — obs,(N,1,84,84) action,(N,) next_obs, reward, done
                              + true_entities (N, E, 5)  [x,y,vx,vy,effector]  (privileged; eval-only)
The MODEL consumes obs/action/next_obs (pixels). true_entities is for probes/gates ONLY — never the model path.
"""
from __future__ import annotations
import argparse, os
import numpy as np
from . import GAMES, NOOP, FIRE, UP, DOWN
from .render import Renderer


def _policy(name, seed, game):
    """Game-agnostic policies. 'random' = decorrelated coverage (the recipe's data diet).
    'tracking' = move the effector toward the ball on its OWN axis (works for H or V effector)."""
    rng = np.random.default_rng(seed)
    if name == "random":
        acts = [NOOP, FIRE, UP, DOWN]
        return lambda info: int(rng.choice(acts))

    def track(info):
        ball = next((e for e in info["entities"] if e.name == "ball"), None)
        eff = next((e for e in info["entities"] if e.effector), None)
        if ball is None or eff is None:
            return FIRE if rng.random() < 0.1 else NOOP
        # decide which axis the effector lives on from its degrees of freedom (h vs v paddle box)
        vertical = eff.h > eff.w
        if vertical:
            return DOWN if ball.y > eff.y else UP
        a = FIRE if rng.random() < 0.05 else NOOP        # breakout: must launch
        return DOWN if ball.x > eff.x else (UP if ball.x < eff.x else a)
    return track


def generate(game, n_episodes, out, policy="random", base_seed=0, max_steps=600):
    Cls = GAMES[game]; os.makedirs(out, exist_ok=True)
    seeds, traces = [], []
    obs, act, nxt, rew, done, ents = [], [], [], [], [], []
    for i in range(n_episodes):
        seed = base_seed + i; g = Cls(); g.reset(seed); r = Renderer(g, 84, 84, grayscale=True)
        pol = _policy(policy, seed, g)
        prev = r.render().astype(np.float32) / 255.0
        prev_info = g.info(); trace = []
        for _ in range(max_steps):
            a = pol(prev_info); trace.append(a)
            info, reward, d = g.step(a)
            cur = r.render().astype(np.float32) / 255.0
            E = info["entities"]
            te = np.array([[e.x, e.y, e.vx, e.vy, float(e.effector)] for e in E], np.float32)
            obs.append(prev[None]); act.append(a); nxt.append(cur[None]); rew.append(reward); done.append(d)
            ents.append(te)
            prev, prev_info = cur, info
            if d: break
        seeds.append(seed); traces.append(np.array(trace, np.int64))
    # records (source of truth)
    np.savez_compressed(os.path.join(out, "records.npz"),
                        game=game, policy=policy, seeds=np.array(seeds, np.int64),
                        traces=np.array(traces, dtype=object))
    # transitions; pad entity arrays to the max entity count (E varies per game, fixed within a game)
    Emax = max(e.shape[0] for e in ents)
    te = np.zeros((len(ents), Emax, 5), np.float32)
    for k, e in enumerate(ents):
        te[k, :e.shape[0]] = e
    np.savez_compressed(os.path.join(out, "transitions.npz"),
                        obs=np.array(obs, np.float32), action=np.array(act, np.int64),
                        next_obs=np.array(nxt, np.float32), reward=np.array(rew, np.float32),
                        done=np.array(done, bool), true_entities=te)
    print(f"[{game}] {len(seeds)} eps -> {len(obs)} transitions, {Emax} entities; saved to {out}/")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True, choices=list(GAMES))
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--policy", default="random", choices=["random", "tracking"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--base-seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=600)
    a = ap.parse_args()
    generate(a.game, a.episodes, a.out or f"data/{a.game}", a.policy, a.base_seed, a.max_steps)
