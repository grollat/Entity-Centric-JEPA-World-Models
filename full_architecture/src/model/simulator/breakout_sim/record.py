"""
Recorder + replay.

Because the sim is deterministic, the canonical record is just
**seed + config + action trace** (spec §5). Frames and true state regenerate on
replay, losslessly — so episodes are tiny on disk. `replay()` reconstructs the
exact frames and symbolic states; `verify_replay()` is the determinism gate.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .core import BreakoutConfig
from .env import BreakoutEnv


@dataclass
class EpisodeRecord:
    game_id: str
    seed: int
    config: dict
    source: str                       # "human" | "agent:<name>" | "random"
    actions: List[int]
    rewards: List[float] = field(default_factory=list)
    outcome: str = "unknown"          # "win" | "loss" | "truncated"
    total_return: float = 0.0
    length: int = 0

    def save(self, path: str):
        np.savez_compressed(
            path,
            actions=np.asarray(self.actions, dtype=np.int64),
            rewards=np.asarray(self.rewards, dtype=np.float32),
            meta=json.dumps({
                "game_id": self.game_id, "seed": self.seed,
                "config": self.config, "source": self.source,
                "outcome": self.outcome, "total_return": self.total_return,
                "length": self.length,
            }),
        )

    @staticmethod
    def load(path: str) -> "EpisodeRecord":
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        return EpisodeRecord(
            game_id=meta["game_id"], seed=meta["seed"], config=meta["config"],
            source=meta["source"], actions=d["actions"].tolist(),
            rewards=d["rewards"].tolist(), outcome=meta["outcome"],
            total_return=meta["total_return"], length=meta["length"],
        )


def _make_env(config: dict, **env_kwargs) -> BreakoutEnv:
    return BreakoutEnv(BreakoutConfig.from_dict(config), **env_kwargs)


def replay(record: EpisodeRecord, return_frames: bool = True,
           return_states: bool = True, **env_kwargs):
    """Regenerate (frames, states, rewards) from a record, losslessly.

    Returns a dict with any of: 'frames' (T+1, C, H, W) uint8/float,
    'states' (list of true-state dicts, length T+1), 'rewards' (T,).
    """
    env = _make_env(record.config, **env_kwargs)
    obs, info = env.reset(seed=record.seed)
    frames = [obs] if return_frames else None
    states = [info] if return_states else None
    rewards = []
    for a in record.actions:
        obs, r, term, trunc, info = env.step(int(a))
        rewards.append(r)
        if return_frames:
            frames.append(obs)
        if return_states:
            states.append(info)
        if term or trunc:
            break
    out = {"rewards": np.asarray(rewards, dtype=np.float32)}
    if return_frames:
        out["frames"] = np.stack(frames)
    if return_states:
        out["states"] = states
    return out


def verify_replay(record: EpisodeRecord, **env_kwargs) -> bool:
    """Determinism gate: two replays of the same record are bitwise identical."""
    a = replay(record, return_states=False, **env_kwargs)["frames"]
    b = replay(record, return_states=False, **env_kwargs)["frames"]
    return bool(np.array_equal(a, b))


def record_episode(env: BreakoutEnv, policy, seed: int, game_id: str,
                   source: str, max_steps: int = 10000) -> EpisodeRecord:
    """Roll a policy through `env`, logging the action trace (+ rewards)."""
    obs, info = env.reset(seed=seed)
    actions, rewards = [], []
    total = 0.0
    outcome = "truncated"
    for _ in range(max_steps):
        a = int(policy(obs, info))
        obs, r, term, trunc, info = env.step(a)
        actions.append(a)
        rewards.append(float(r))
        total += r
        if term:
            outcome = "win" if info["bricks"].sum() == 0 else "loss"
            break
        if trunc:
            outcome = "truncated"
            break
    return EpisodeRecord(
        game_id=game_id, seed=seed, config=env.cfg.to_dict(), source=source,
        actions=actions, rewards=rewards, outcome=outcome,
        total_return=float(total), length=len(actions),
    )
