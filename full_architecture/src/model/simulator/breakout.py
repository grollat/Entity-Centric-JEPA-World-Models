"""
BreakoutAdapter — wraps Phase-1's FROZEN `BreakoutCore` into the unified `GameCore` schema, so the same
engine/renderer/loaders that run Pong also run Breakout. Zero changes to Phase-1 physics: we only re-shape
its `info()` into the generic {entities, field, ...} schema.

This is the unified engine's whole point — Breakout becomes "just another game behind the interface", which
is what lets Part B ask whether the frozen model ports without the pipeline forking per game.

Mapping:
  ball, paddle           -> entities (paddle is the effector; Breakout's effector is HORIZONTAL)
  bricks (rows×cols)     -> field grid  (+ field_geom so the shared renderer can place cells)
  RIGHT/LEFT actions     -> reuse slots 2/3 (Pong calls the same slots DOWN/UP — the per-game meaning differs)
"""
from __future__ import annotations
import os, sys
import numpy as np
from .core import GameCore, Entity, NOOP, FIRE, DOWN, UP, LEFT, RIGHT
# unified action → BreakoutCore action (BreakoutCore: NOOP0/FIRE1/RIGHT2/LEFT3). LEFT/RIGHT arrows now move the
# paddle naturally; DOWN/UP kept mapping to RIGHT/LEFT for back-compat with the data.py horizontal policy.
_ACT = {NOOP: 0, FIRE: 1, RIGHT: 2, LEFT: 3, DOWN: 2, UP: 3}

# the Breakout core now lives INSIDE the canonical simulator/ (self-contained; no phase1 dependency).
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from breakout_sim.core import BreakoutCore, BreakoutConfig  # noqa: E402


class BreakoutCore_Adapter(GameCore):
    def __init__(self, cfg: BreakoutConfig = None):
        self._core = BreakoutCore(cfg)
        self.width = self._core.cfg.width
        self.height = self._core.cfg.height

    def reset(self, seed: int) -> dict:
        self._core.reset(int(seed))
        return self.info()

    def step(self, action: int):
        info, reward, term, trunc = self._core.step(_ACT.get(int(action), 0))
        return self.info(), float(reward), bool(term or trunc)

    def info(self) -> dict:
        c = self._core.cfg; b = self._core
        ents = [
            Entity("ball", b.ball_x, b.ball_y, b.ball_vx, b.ball_vy, 2 * c.ball_radius, 2 * c.ball_radius, 255),
            Entity("paddle", b.paddle_x, c.paddle_y + c.paddle_height / 2, b.paddle_vx, 0,
                   c.paddle_width, c.paddle_height, 200, effector=True),
        ]
        # bricks = the dense mutable field; geom lets the shared renderer place each occupied cell
        field = b.bricks.astype(np.float32).copy()
        field_geom = (b.brick_left, c.brick_top, b.brick_w, b.brick_h)
        return dict(entities=ents, field=field, field_geom=field_geom,
                    score=float(b.score), lives=int(b.lives), done=bool(b.terminated or b.truncated),
                    width=c.width, height=c.height, events=list(b.events))
