"""
Streaming transition loader for the watch loop.

The sim's records are tiny (seed + action trace). Materialising every frame as
float32 is memory-infeasible (120k stacks ~ tens of GB), so we instead:
  1. replay each record ONCE into a compact per-episode sequence of single
     84x84 grayscale frames (uint8),
  2. build the 4-frame stacks + (obs, next_obs) transitions lazily on demand,
     reproducing the env's stacking semantics exactly (reset fills the stack
     with the first frame; each step appends one).

Also exposes the privileged true-state targets (ball x,y,vx,vy; paddle x,vx)
for the Phase-3 probe — never used in training, only evaluation.
"""
from __future__ import annotations

import glob
import os
from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:                                                   # phase-1 Breakout training-data loaders — NOT on the deployed
    from breakout_sim.core import BreakoutConfig       # 5-game path (proposer/world-model use `simulator`); guarded so a
    from breakout_sim.env import BreakoutEnv           # missing breakout_sim doesn't break the vendored transporter import.
    from breakout_sim.record import EpisodeRecord      # noqa: E402
except ImportError:
    BreakoutConfig = BreakoutEnv = EpisodeRecord = None


def _replay_single_frames(rec: EpisodeRecord):
    """Replay a record into (frames[T+1,84,84] uint8, states list len T+1)."""
    env = BreakoutEnv(BreakoutConfig.from_dict(rec.config),
                      obs_size=84, frame_stack=1, grayscale=True, scale_obs=False)
    obs, info = env.reset(seed=rec.seed)
    frames = [obs[0]]            # obs is (1,84,84) -> take the single channel
    states = [info]
    for a in rec.actions:
        obs, r, term, trunc, info = env.step(int(a))
        frames.append(obs[0])
        states.append(info)
        if term or trunc:
            break
    return np.stack(frames).astype(np.uint8), states


class TransitionDataset(Dataset):
    """Yields (obs4, action, next_obs4, true_ball, true_paddle).

    obs4 / next_obs4 are float32 (4,84,84) in [0,1]. Stacks are built from the
    cached single-frame sequences with clamp-at-0 padding (matches env reset).
    """
    def __init__(self, records: List[EpisodeRecord], stack: int = 4, stride: int = 1):
        self.stack = stack
        self.stride = stride
        self.frames: List[np.ndarray] = []   # per-episode (Ti+1,84,84) uint8
        self.states: List[list] = []
        self.actions: List[list] = []        # per-episode action trace
        self.index = []                       # (ep, t) for each transition t->t+1
        for ep, rec in enumerate(records):
            f, s = _replay_single_frames(rec)
            self.frames.append(f)
            self.states.append(s)
            self.actions.append(rec.actions)
            T = f.shape[0] - 1                # number of transitions
            for t in range(T):
                self.index.append((ep, t))

    def __len__(self):
        return len(self.index)

    def _stack_at(self, ep: int, end: int) -> np.ndarray:
        """Stack ending at frame `end`, frames spaced `stride` apart so the stack
        spans real motion; clamp-padded at 0."""
        f = self.frames[ep]
        idx = [max(0, end - (self.stack - 1 - k) * self.stride) for k in range(self.stack)]
        return f[idx].astype(np.float32) / 255.0   # (stack,84,84)

    def __getitem__(self, i):
        ep, t = self.index[i]
        obs = self._stack_at(ep, t)
        nxt = self._stack_at(ep, t + 1)
        s = self.states[ep][t]
        ball = np.array([s["ball"]["x"], s["ball"]["y"],
                         s["ball"]["vx"], s["ball"]["vy"]], dtype=np.float32)
        paddle = np.array([s["paddle"]["x"], s["paddle"]["vx"]], dtype=np.float32)
        action = np.int64(self.actions[ep][t])  # action taken at step t
        return (torch.from_numpy(obs), torch.tensor(action),
                torch.from_numpy(nxt), torch.from_numpy(ball),
                torch.from_numpy(paddle))


class SequenceDataset(Dataset):
    """Yields (obs_seq[H+1,4,84,84], actions[H], true_ball[4], true_paddle[2]).

    For k-step prediction: obs_seq are the frame stacks at t, t+1, ..., t+H, and
    actions are a_t..a_{t+H-1}. Same lazy frame-stack reconstruction as
    TransitionDataset. true_* are the privileged probe targets at time t.
    """
    def __init__(self, records: List[EpisodeRecord], stack: int = 4, horizon: int = 4,
                 stride: int = 1):
        self.stack = stack
        self.horizon = horizon
        self.stride = stride
        self.frames, self.states, self.actions, self.index = [], [], [], []
        for ep, rec in enumerate(records):
            f, s = _replay_single_frames(rec)
            self.frames.append(f)
            self.states.append(s)
            self.actions.append(rec.actions)
            T = f.shape[0] - 1
            # need stacks ending at t, t+stride, ..., t+horizon*stride
            for t in range(T - horizon * stride):
                self.index.append((ep, t))

    def __len__(self):
        return len(self.index)

    def _stack_at(self, ep, end):
        f = self.frames[ep]
        idx = [max(0, end - (self.stack - 1 - k) * self.stride) for k in range(self.stack)]
        return f[idx].astype(np.float32) / 255.0

    def __getitem__(self, i):
        ep, t = self.index[i]
        st = self.stride
        obs_seq = np.stack([self._stack_at(ep, t + h * st) for h in range(self.horizon + 1)])
        # action at the start of each strided interval
        acts = self.actions[ep]
        actions = np.asarray([acts[min(t + h * st, len(acts) - 1)]
                              for h in range(self.horizon)], dtype=np.int64)
        s = self.states[ep][t]
        ball = np.array([s["ball"]["x"], s["ball"]["y"],
                         s["ball"]["vx"], s["ball"]["vy"]], dtype=np.float32)
        paddle = np.array([s["paddle"]["x"], s["paddle"]["vx"]], dtype=np.float32)
        return (torch.from_numpy(obs_seq), torch.from_numpy(actions),
                torch.from_numpy(ball), torch.from_numpy(paddle))


def load_records(records_dir, limit: Optional[int] = None) -> List[EpisodeRecord]:
    """Load records from one dir, a comma-separated string, or a list of dirs.

    `limit` caps episodes PER directory (so a 'tracking,random' split stays
    balanced rather than being dominated by whichever dir is listed first).
    """
    if isinstance(records_dir, str):
        dirs = [d for d in records_dir.split(",") if d]
    else:
        dirs = list(records_dir)
    records = []
    for d in dirs:
        paths = sorted(glob.glob(os.path.join(d, "*.npz")))
        if limit:
            paths = paths[:limit]
        records.extend(EpisodeRecord.load(p) for p in paths)
    return records


def make_dataset(records_dir="data/records", limit: Optional[int] = None,
                 stack: int = 4, stride: int = 1) -> TransitionDataset:
    records = load_records(records_dir, limit)
    return TransitionDataset(records, stack=stack, stride=stride)


def make_seq_dataset(records_dir="data/records", limit: Optional[int] = None,
                     stack: int = 4, horizon: int = 4, stride: int = 1) -> SequenceDataset:
    records = load_records(records_dir, limit)
    return SequenceDataset(records, stack=stack, horizon=horizon, stride=stride)
