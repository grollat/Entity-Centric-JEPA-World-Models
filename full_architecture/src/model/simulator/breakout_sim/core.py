"""
BreakoutCore — a pure, deterministic Breakout physics core.

No rendering, no I/O, no gym. Just state + a deterministic `step`. Everything
downstream (renderer, gym env, recorder, the JEPA's privileged-state probes)
reads from the `info`/`state` this exposes.

The one hard rule from the spec: the *model* only ever sees pixels. The exact
symbolic entity state lives here and is surfaced through `info()` for
evaluation / reward / debugging only.

Coordinate system: origin top-left, +x right, +y down. Units are abstract
"sim units"; the renderer maps them to pixels, so physics is resolution
independent.

Determinism: fixed `dt`, sub-stepped (swept) collision to prevent tunnelling,
and the only stochasticity (launch direction) flows through a seeded
`numpy.random.Generator`. Same (seed, config, action-trace) => identical state.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

# Actions match Atari Breakout.
NOOP, FIRE, RIGHT, LEFT = 0, 1, 2, 3
ACTION_MEANINGS = {NOOP: "NOOP", FIRE: "FIRE", RIGHT: "RIGHT", LEFT: "LEFT"}


@dataclass
class BreakoutConfig:
    """All the research knobs live here (spec §8). Pure data, JSON-friendly."""
    # Playfield (sim units)
    width: float = 200.0
    height: float = 240.0

    # Paddle
    paddle_width: float = 32.0
    paddle_height: float = 6.0
    paddle_y: float = 220.0          # top edge of the paddle
    paddle_speed: float = 4.0        # sim units per tick

    # Ball
    ball_radius: float = 2.5
    ball_speed: float = 3.0          # constant speed (magnitude of velocity)
    launch_angle_deg: float = 35.0   # angle off vertical at launch
    max_bounce_angle_deg: float = 60.0  # paddle "english": edge hit angle

    # Bricks — the entity-count knob
    brick_rows: int = 6
    brick_cols: int = 8
    brick_top: float = 40.0          # y of the top of the brick field
    brick_region_height: float = 60.0
    brick_side_margin: float = 8.0   # gap from the side walls
    brick_gap: float = 1.0           # gap between bricks
    row_points: Optional[List[int]] = None  # per-row scores (top = highest)

    # Rules
    lives: int = 5
    max_steps: int = 4000

    # Reward shaping (spec §3)
    reward_mode: str = "points"      # "points" | "simple"
    win_bonus: float = 0.0
    life_loss_penalty: float = 0.0   # subtracted (>=0) when a life is lost

    # Physics
    dt: float = 1.0
    max_substep_disp: float = 1.0    # max ball displacement per collision substep

    # Keep-alive (control testing): never terminate on clearing bricks; the ball
    # bounces off the top wall and the only way to end is losing the ball.
    endless: bool = False

    def resolved_row_points(self) -> List[int]:
        if self.row_points is not None:
            assert len(self.row_points) == self.brick_rows
            return list(self.row_points)
        # Default: top rows worth more, classic Breakout-ish ramp.
        # e.g. 6 rows -> [7,7,4,4,1,1]-style; here a simple decreasing ramp.
        base = [7, 7, 4, 4, 1, 1]
        if self.brick_rows <= len(base):
            return base[: self.brick_rows]
        # Extend smoothly for larger grids.
        return [max(1, 7 - (r * 6) // max(1, self.brick_rows - 1)) for r in range(self.brick_rows)]

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "BreakoutConfig":
        fields = {f.name for f in dataclasses.fields(BreakoutConfig)}
        return BreakoutConfig(**{k: v for k, v in d.items() if k in fields})


class BreakoutCore:
    """Deterministic state + physics. The single source of truth."""

    def __init__(self, config: Optional[BreakoutConfig] = None):
        self.cfg = config or BreakoutConfig()
        self._rng = np.random.default_rng()
        # State (initialised in reset)
        self.tick = 0
        self.score = 0
        self.lives = 0
        self.ball_x = 0.0
        self.ball_y = 0.0
        self.ball_vx = 0.0
        self.ball_vy = 0.0
        self.launched = False
        self.paddle_x = 0.0           # paddle CENTER x
        self.paddle_vx = 0.0
        self.bricks = np.zeros((self.cfg.brick_rows, self.cfg.brick_cols), dtype=np.uint8)
        self._row_points = np.asarray(self.cfg.resolved_row_points(), dtype=np.int64)
        self.terminated = False
        self.truncated = False
        self.events: List[str] = []
        self._brick_geom()

    # ---- geometry helpers -------------------------------------------------
    def _brick_geom(self):
        c = self.cfg
        self.brick_left = c.brick_side_margin
        self.brick_field_w = c.width - 2 * c.brick_side_margin
        self.brick_w = self.brick_field_w / c.brick_cols
        self.brick_h = c.brick_region_height / c.brick_rows

    def _brick_rect(self, r: int, col: int):
        """Return (x0, y0, x1, y1) of brick (r, col), inset by the gap."""
        g = self.cfg.brick_gap / 2.0
        x0 = self.brick_left + col * self.brick_w + g
        x1 = self.brick_left + (col + 1) * self.brick_w - g
        y0 = self.cfg.brick_top + r * self.brick_h + g
        y1 = self.cfg.brick_top + (r + 1) * self.brick_h - g
        return x0, y0, x1, y1

    # ---- lifecycle --------------------------------------------------------
    def reset(self, seed: Optional[int] = None):
        c = self.cfg
        self._rng = np.random.default_rng(seed)
        self.tick = 0
        self.score = 0
        self.lives = c.lives
        self.paddle_x = c.width / 2.0
        self.paddle_vx = 0.0
        self.bricks = np.ones((c.brick_rows, c.brick_cols), dtype=np.uint8)
        self.terminated = False
        self.truncated = False
        self.events = []
        self._reset_ball()
        return self.info()

    def _reset_ball(self):
        """Park the ball on the paddle, unlaunched."""
        self.launched = False
        self.ball_x = self.paddle_x
        self.ball_y = self.cfg.paddle_y - self.cfg.ball_radius - 0.5
        self.ball_vx = 0.0
        self.ball_vy = 0.0

    def _launch(self):
        c = self.cfg
        ang = np.deg2rad(c.launch_angle_deg)
        # Deterministic-but-seeded left/right launch.
        sign = 1.0 if self._rng.random() < 0.5 else -1.0
        self.ball_vx = sign * c.ball_speed * np.sin(ang)
        self.ball_vy = -c.ball_speed * np.cos(ang)  # upward
        self.launched = True

    # ---- the step ---------------------------------------------------------
    def step(self, action: int):
        """Advance one tick. Returns (info, reward, terminated, truncated)."""
        if self.terminated or self.truncated:
            return self.info(), 0.0, self.terminated, self.truncated

        c = self.cfg
        self.events = []
        reward = 0.0

        # --- paddle ---
        prev_px = self.paddle_x
        if action == RIGHT:
            self.paddle_x += c.paddle_speed
        elif action == LEFT:
            self.paddle_x -= c.paddle_speed
        half = c.paddle_width / 2.0
        self.paddle_x = float(np.clip(self.paddle_x, half, c.width - half))
        self.paddle_vx = self.paddle_x - prev_px

        # --- ball ---
        if not self.launched:
            # Ball rides the paddle until FIRE.
            self.ball_x = self.paddle_x
            self.ball_y = c.paddle_y - c.ball_radius - 0.5
            if action == FIRE:
                self._launch()
        else:
            reward += self._advance_ball()

        # --- termination ---
        if self.bricks.sum() == 0 and not c.endless:
            self.terminated = True
            self.events.append("win")
            reward += c.win_bonus
        if self.lives <= 0:
            self.terminated = True

        self.tick += 1
        if self.tick >= c.max_steps and not self.terminated:
            self.truncated = True

        return self.info(), float(reward), self.terminated, self.truncated

    def _advance_ball(self) -> float:
        """Swept/sub-stepped motion + collisions for one tick. Returns reward."""
        c = self.cfg
        reward = 0.0
        # Total displacement this tick, split into substeps small enough that
        # the ball never jumps more than `max_substep_disp` (no tunnelling).
        speed = float(np.hypot(self.ball_vx, self.ball_vy))
        disp = speed * c.dt
        n_sub = max(1, int(np.ceil(disp / c.max_substep_disp)))
        sub_dt = c.dt / n_sub

        for _ in range(n_sub):
            self.ball_x += self.ball_vx * sub_dt
            self.ball_y += self.ball_vy * sub_dt
            self._collide_walls()
            reward += self._collide_bricks()
            self._collide_paddle()
            if self._check_life_lost():
                break
        return reward

    def _collide_walls(self):
        c = self.cfg
        r = c.ball_radius
        if self.ball_x - r < 0.0:
            self.ball_x = r
            self.ball_vx = abs(self.ball_vx)
            self.events.append("wall_bounce")
        elif self.ball_x + r > c.width:
            self.ball_x = c.width - r
            self.ball_vx = -abs(self.ball_vx)
            self.events.append("wall_bounce")
        if self.ball_y - r < 0.0:
            self.ball_y = r
            self.ball_vy = abs(self.ball_vy)
            self.events.append("wall_bounce")

    def _collide_paddle(self):
        c = self.cfg
        r = c.ball_radius
        if self.ball_vy <= 0:
            return  # only catch a descending ball
        px0 = self.paddle_x - c.paddle_width / 2.0
        px1 = self.paddle_x + c.paddle_width / 2.0
        py0 = c.paddle_y
        py1 = c.paddle_y + c.paddle_height
        # AABB overlap (ball as a square of half-size r)
        if (self.ball_x + r >= px0 and self.ball_x - r <= px1
                and self.ball_y + r >= py0 and self.ball_y - r <= py1):
            # Reflect with "english": offset in [-1, 1] across the paddle face.
            offset = (self.ball_x - self.paddle_x) / (c.paddle_width / 2.0)
            offset = float(np.clip(offset, -1.0, 1.0))
            ang = np.deg2rad(c.max_bounce_angle_deg) * offset
            self.ball_vx = c.ball_speed * np.sin(ang)
            self.ball_vy = -c.ball_speed * np.cos(ang)  # always sent upward
            self.ball_y = py0 - r                        # place just above paddle
            self.events.append("paddle_bounce")

    def _collide_bricks(self) -> float:
        c = self.cfg
        r = c.ball_radius
        if self.bricks.sum() == 0:
            return 0.0
        # Candidate cells overlapping the ball's AABB.
        col0 = int(np.floor((self.ball_x - r - self.brick_left) / self.brick_w))
        col1 = int(np.floor((self.ball_x + r - self.brick_left) / self.brick_w))
        row0 = int(np.floor((self.ball_y - r - c.brick_top) / self.brick_h))
        row1 = int(np.floor((self.ball_y + r - c.brick_top) / self.brick_h))
        reward = 0.0
        best = None  # (min_overlap, row, col, axis)
        for rr in range(row0, row1 + 1):
            for cc in range(col0, col1 + 1):
                if not (0 <= rr < c.brick_rows and 0 <= cc < c.brick_cols):
                    continue
                if self.bricks[rr, cc] == 0:
                    continue
                bx0, by0, bx1, by1 = self._brick_rect(rr, cc)
                ox = min(self.ball_x + r, bx1) - max(self.ball_x - r, bx0)
                oy = min(self.ball_y + r, by1) - max(self.ball_y - r, by0)
                if ox > 0 and oy > 0:
                    pen = min(ox, oy)
                    axis = "x" if ox < oy else "y"
                    if best is None or pen < best[0]:
                        best = (pen, rr, cc, axis, ox, oy, bx0, by0, bx1, by1)
        if best is None:
            return 0.0
        _, rr, cc, axis, ox, oy, bx0, by0, bx1, by1 = best
        # Remove brick + score.
        self.bricks[rr, cc] = 0
        pts = int(self._row_points[rr]) if c.reward_mode == "points" else 1
        self.score += pts
        reward += pts
        self.events.append(f"brick_hit({rr},{cc})")
        # Reflect along the shallow-penetration axis and push the ball out.
        if axis == "x":
            if self.ball_x < (bx0 + bx1) / 2.0:
                self.ball_x = bx0 - r
            else:
                self.ball_x = bx1 + r
            self.ball_vx = -self.ball_vx
        else:
            if self.ball_y < (by0 + by1) / 2.0:
                self.ball_y = by0 - r
            else:
                self.ball_y = by1 + r
            self.ball_vy = -self.ball_vy
        return reward

    def _check_life_lost(self) -> bool:
        c = self.cfg
        if self.ball_y - c.ball_radius > c.height:
            self.lives -= 1
            self.events.append("life_lost")
            if c.life_loss_penalty:
                self.score -= 0  # score untouched; penalty is reward-only
            if self.lives > 0:
                self._reset_ball()
            return True
        return False

    # ---- observation of TRUE state (privileged; never to the model) -------
    def info(self) -> dict:
        return {
            "ball": {"x": float(self.ball_x), "y": float(self.ball_y),
                     "vx": float(self.ball_vx), "vy": float(self.ball_vy)},
            "paddle": {"x": float(self.paddle_x), "vx": float(self.paddle_vx)},
            "bricks": self.bricks.copy(),
            "launched": bool(self.launched),
            "score": int(self.score),
            "lives": int(self.lives),
            "tick": int(self.tick),
            "events": list(self.events),
        }

    def state_vector(self) -> np.ndarray:
        """Flat float32 true-state vector (handy as a probe target / cache)."""
        head = np.array([self.ball_x, self.ball_y, self.ball_vx, self.ball_vy,
                         self.paddle_x, self.paddle_vx,
                         float(self.launched), float(self.score),
                         float(self.lives), float(self.tick)], dtype=np.float32)
        return np.concatenate([head, self.bricks.astype(np.float32).ravel()])
