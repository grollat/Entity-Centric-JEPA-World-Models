"""
Dataset recording for the homemade-Atari games. Because every game is deterministic, the canonical record is
(game, seed, action-trace) — frames + privileged state regenerate on replay — but we also materialize the
transitions (pixels) for convenience.

Output layout (one run = one timestamped folder):
    data/<game>/<YYYYmmdd-HHMMSS>/
        meta.json          run params (game, policy, episodes, seeds, counts)
        records.npz        game, seeds, action traces, policy  (tiny; the source of truth)
        transitions.npz    obs (N,1,84,84), action (N,), next_obs (N,1,84,84), reward, done,
                           true_entities (N,E,5) [x,y,vx,vy,effector]  (privileged; eval/probes only)

CLI:
    python -m data.record --game pacman --episodes 200
    python -m data.record --game all    --episodes 200        # every game
"""
from __future__ import annotations
import argparse, json, os
from datetime import datetime
import numpy as np
from games import GAMES
from core.game import NOOP, FIRE, UP, DOWN
from core.render import Renderer

DATA_ROOT = os.path.dirname(os.path.abspath(__file__))          # datasets land under data/<game>/<timestamp>/


def _policy(name, seed):
    """Game-agnostic policies. 'random' = decorrelated coverage. 'tracking' = move the effector toward the ball
    on its OWN axis (works for a horizontal OR vertical effector)."""
    rng = np.random.default_rng(seed)
    if name == "random":
        acts = [NOOP, FIRE, UP, DOWN]
        return lambda info: int(rng.choice(acts))

    def track(info):
        ball = next((e for e in info["entities"] if e.name == "ball"), None)
        eff = next((e for e in info["entities"] if e.effector), None)
        if ball is None or eff is None:
            return FIRE if rng.random() < 0.1 else NOOP
        if eff.h > eff.w:                                        # vertical effector (Pong)
            return DOWN if ball.y > eff.y else UP
        a = FIRE if rng.random() < 0.05 else NOOP                # horizontal effector (Breakout): must launch
        return DOWN if ball.x > eff.x else (UP if ball.x < eff.x else a)
    return track


def record(game, n_episodes=200, policy="random", base_seed=0, max_steps=600, out_root=DATA_ROOT, stamp=None):
    """Roll out `n_episodes` and write one timestamped dataset folder. Returns the folder path."""
    if game not in GAMES:
        raise ValueError(f"unknown game {game!r}; choose from {list(GAMES)}")
    stamp = stamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    out = os.path.join(out_root, game, stamp)
    os.makedirs(out, exist_ok=True)
    Cls = GAMES[game]
    seeds, traces = [], []
    obs, act, nxt, rew, done, ents = [], [], [], [], [], []
    for i in range(n_episodes):
        seed = base_seed + i
        g = Cls(); g.reset(seed); r = Renderer(g, 84, 84, grayscale=True)
        pol = _policy(policy, seed)
        prev = r.render().astype(np.float32) / 255.0
        prev_info = g.info(); trace = []
        for _ in range(max_steps):
            a = pol(prev_info); trace.append(a)
            info, reward, d = g.step(a)
            cur = r.render().astype(np.float32) / 255.0
            te = np.array([[e.x, e.y, e.vx, e.vy, float(e.effector)] for e in info["entities"]], np.float32)
            obs.append(prev[None]); act.append(a); nxt.append(cur[None]); rew.append(reward); done.append(d)
            ents.append(te)
            prev, prev_info = cur, info
            if d:
                break
        seeds.append(seed); traces.append(np.array(trace, np.int64))
    np.savez_compressed(os.path.join(out, "records.npz"),
                        game=game, policy=policy, seeds=np.array(seeds, np.int64),
                        traces=np.array(traces, dtype=object))
    Emax = max(e.shape[0] for e in ents)                        # pad entity arrays to the game's max entity count
    te = np.zeros((len(ents), Emax, 5), np.float32)
    for k, e in enumerate(ents):
        te[k, :e.shape[0]] = e
    np.savez_compressed(os.path.join(out, "transitions.npz"),
                        obs=np.array(obs, np.float32), action=np.array(act, np.int64),
                        next_obs=np.array(nxt, np.float32), reward=np.array(rew, np.float32),
                        done=np.array(done, bool), true_entities=te)
    meta = dict(game=game, policy=policy, episodes=n_episodes, base_seed=base_seed, max_steps=max_steps,
                transitions=len(obs), entities=int(Emax), created=stamp)
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[{game}] {len(seeds)} eps -> {len(obs)} transitions, {Emax} entities  ->  {out}")
    return out


def main():
    ap = argparse.ArgumentParser(description="Record training datasets for the homemade-Atari games.")
    ap.add_argument("--game", default="all", choices=["all"] + list(GAMES))
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--policy", default="random", choices=["random", "tracking"])
    ap.add_argument("--base-seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=600)
    a = ap.parse_args()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")            # one shared stamp so an "all" run groups together
    games = list(GAMES) if a.game == "all" else [a.game]
    for g in games:
        record(g, a.episodes, a.policy, a.base_seed, a.max_steps, stamp=stamp)


if __name__ == "__main__":
    main()
