"""
Policies for generating watch-data and for the practice baselines.

A policy is `f(obs, info) -> action`. Note: `obs` is pixels (what a real agent
sees); the *scripted* policies here are allowed to peek at `info` (true state)
only because they exist to GENERATE data, not to be the world model. The JEPA
never sees `info`.
"""
from __future__ import annotations

import numpy as np

from .core import FIRE, LEFT, NOOP, RIGHT


class RandomPolicy:
    """Uniform random actions — broad dynamics coverage (spec wants this)."""
    def __init__(self, seed: int = 0, fire_bias: float = 0.1):
        self.rng = np.random.default_rng(seed)
        self.fire_bias = fire_bias

    def __call__(self, obs, info):
        if not info["launched"]:
            # Nudge toward launching so episodes actually start.
            if self.rng.random() < 0.25:
                return FIRE
        if self.rng.random() < self.fire_bias:
            return FIRE
        return int(self.rng.integers(0, 4))


class TrackingPolicy:
    """Heuristic 'expert-ish' player: launch, then chase the ball's x.

    Privileged (reads info) — used only to produce competent demonstrations and
    as the scripted baseline for the practice phase. Slight noise keeps the data
    from being a single degenerate trajectory.
    """
    def __init__(self, seed: int = 0, noise: float = 0.05, deadzone: float = 2.0):
        self.rng = np.random.default_rng(seed)
        self.noise = noise
        self.deadzone = deadzone

    def __call__(self, obs, info):
        if not info["launched"]:
            return FIRE
        if self.rng.random() < self.noise:
            return int(self.rng.integers(0, 4))
        bx = info["ball"]["x"]
        px = info["paddle"]["x"]
        if bx < px - self.deadzone:
            return LEFT
        if bx > px + self.deadzone:
            return RIGHT
        return NOOP


def make_policy(name: str, seed: int = 0):
    if name == "random":
        return RandomPolicy(seed)
    if name == "tracking":
        return TrackingPolicy(seed)
    raise ValueError(f"unknown policy: {name}")
