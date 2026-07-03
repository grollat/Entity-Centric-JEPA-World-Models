"""
AgentRunner — bulk, reproducible episode generation for the watch loop.

Generates N episodes with a chosen policy, saves compact (seed+action) records,
and builds a transition dataset `(obs, action, next_obs, reward, terminated)`
plus the privileged true-state targets the JEPA probe reads. Frames regenerate
from records, so the saved transition cache is optional / for speed.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .core import BreakoutConfig
from .env import BreakoutEnv
from .policies import make_policy
from .record import EpisodeRecord, record_episode


def generate_episodes(n_episodes: int,
                      config: Optional[BreakoutConfig] = None,
                      policy_name: str = "tracking",
                      base_seed: int = 0,
                      out_dir: Optional[str] = None,
                      env_kwargs: Optional[dict] = None) -> List[EpisodeRecord]:
    config = config or BreakoutConfig()
    env_kwargs = env_kwargs or {}
    env = BreakoutEnv(config, **env_kwargs)
    records = []
    for i in range(n_episodes):
        seed = base_seed + i
        policy = make_policy(policy_name, seed=seed)
        rec = record_episode(env, policy, seed=seed,
                             game_id=f"{policy_name}-{seed}",
                             source=f"agent:{policy_name}")
        records.append(rec)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            rec.save(os.path.join(out_dir, f"{rec.game_id}.npz"))
    return records


def build_transition_dataset(records: List[EpisodeRecord],
                             scale_obs: bool = True,
                             env_kwargs: Optional[dict] = None):
    """Replay records into arrays the JEPA loader consumes.

    Returns dict of numpy arrays:
      obs        (N, C, H, W)
      action     (N,)
      next_obs   (N, C, H, W)
      reward     (N,)
      terminated (N,)
      true_ball  (N, 4)   ball x,y,vx,vy        (probe targets)
      true_paddle(N, 2)   paddle x,vx           (probe targets)
    """
    from .record import replay  # local import to avoid cycle at import time
    env_kwargs = dict(env_kwargs or {})
    env_kwargs.setdefault("scale_obs", scale_obs)

    obs_l, act_l, nxt_l, rew_l, term_l = [], [], [], [], []
    ball_l, paddle_l = [], []
    for rec in records:
        out = replay(rec, return_frames=True, return_states=True, **env_kwargs)
        frames, states = out["frames"], out["states"]
        T = len(rec.actions)
        for t in range(T):
            obs_l.append(frames[t])
            nxt_l.append(frames[t + 1])
            act_l.append(rec.actions[t])
            rew_l.append(out["rewards"][t])
            # terminated iff this is the last step and the episode ended (not truncated)
            is_last = (t == T - 1)
            term_l.append(bool(is_last and rec.outcome in ("win", "loss")))
            s = states[t]
            ball_l.append([s["ball"]["x"], s["ball"]["y"],
                           s["ball"]["vx"], s["ball"]["vy"]])
            paddle_l.append([s["paddle"]["x"], s["paddle"]["vx"]])
    return {
        "obs": np.stack(obs_l),
        "action": np.asarray(act_l, dtype=np.int64),
        "next_obs": np.stack(nxt_l),
        "reward": np.asarray(rew_l, dtype=np.float32),
        "terminated": np.asarray(term_l, dtype=np.bool_),
        "true_ball": np.asarray(ball_l, dtype=np.float32),
        "true_paddle": np.asarray(paddle_l, dtype=np.float32),
    }


def save_dataset(data: dict, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez_compressed(path, **data)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Bulk Breakout data generation")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--policy", default="tracking", choices=["tracking", "random"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--records-dir", default="data/records")
    p.add_argument("--dataset", default="data/transitions.npz")
    args = p.parse_args()

    recs = generate_episodes(args.episodes, policy_name=args.policy,
                             base_seed=args.seed, out_dir=args.records_dir)
    lengths = [r.length for r in recs]
    returns = [r.total_return for r in recs]
    print(f"generated {len(recs)} episodes | "
          f"mean len {np.mean(lengths):.0f} | mean return {np.mean(returns):.1f} | "
          f"outcomes { {o: sum(r.outcome==o for r in recs) for o in set(r.outcome for r in recs)} }")
    data = build_transition_dataset(recs)
    save_dataset(data, args.dataset)
    hist = np.bincount(data["action"], minlength=4)
    print(f"transitions: {len(data['action'])} | action hist (NOOP,FIRE,R,L) = {hist.tolist()}")
    print(f"saved dataset -> {args.dataset}")
