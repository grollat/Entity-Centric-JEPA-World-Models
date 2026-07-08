"""
ScalesCore — a scale-ISOLATING test sim for the adaptive-layer rung (NOT a game; eval-only). Two distinct,
independently-moving entities of very different EXTENT — a big slow one (~24px) and a small fast one (~3px) —
bouncing freely (no rotation, no maze, no field). Positions are decorrelated by construction (independent
velocities), so the separation off-diagonal isolates RF-vs-spacing, not position correlation.

The point: the fixed φ1(RF8)/φ3(RF36) read is tuned to one scale; here one entity is off-scale, so a per-slot
layer chosen by the entity's geometry should bind both where the fixed read can't.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .core import GameCore, Entity


@dataclass
class ScalesConfig:
    width: float = 200.0
    height: float = 240.0
    big: float = 24.0
    small: float = 3.0
    big_speed: float = 1.6
    small_speed: float = 4.5
    substeps: int = 2


class ScalesCore(GameCore):
    def __init__(self, cfg: ScalesConfig = None):
        self.cfg = cfg or ScalesConfig(); self.width = self.cfg.width; self.height = self.cfg.height

    def _spawn(self, size, speed):
        c = self.cfg; x = self.rng.uniform(size, c.width - size); y = self.rng.uniform(size, c.height - size)
        a = self.rng.uniform(0, 2 * np.pi); return [x, y, np.cos(a) * speed, np.sin(a) * speed]

    def reset(self, seed):
        c = self.cfg; self.rng = np.random.default_rng(int(seed))
        self.big = self._spawn(c.big, c.big_speed); self.small = self._spawn(c.small, c.small_speed)
        self.steps = 0; self.done = False
        return self.info()

    def _move(self, e, size):
        c = self.cfg
        for _ in range(c.substeps):
            e[0] += e[2] / c.substeps; e[1] += e[3] / c.substeps
            if e[0] < size / 2: e[0] = size / 2; e[2] = abs(e[2])
            if e[0] > c.width - size / 2: e[0] = c.width - size / 2; e[2] = -abs(e[2])
            if e[1] < size / 2: e[1] = size / 2; e[3] = abs(e[3])
            if e[1] > c.height - size / 2: e[1] = c.height - size / 2; e[3] = -abs(e[3])

    def step(self, action):
        c = self.cfg; self._move(self.big, c.big); self._move(self.small, c.small)
        self.steps += 1
        return self.info(), 0.0, False

    def info(self):
        c = self.cfg
        ents = [Entity("big", self.big[0], self.big[1], self.big[2], self.big[3], c.big, c.big, 200),
                Entity("small", self.small[0], self.small[1], self.small[2], self.small[3], c.small, c.small, 255)]
        return dict(entities=ents, field=None, score=0.0, lives=0, done=False,
                    width=c.width, height=c.height, events=[])
