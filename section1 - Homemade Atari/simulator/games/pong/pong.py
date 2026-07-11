"""
PongCore — game #2. Pure, deterministic, replayable (seed+actions → identical state), in the GameCore
schema. Same playfield + units + render values as Breakout so the shared 84×84 renderer + the frozen
model consume it unchanged.

The deliberate stressor vs Breakout: the EFFECTOR (my paddle) moves on the VERTICAL axis (Breakout's is
horizontal), and the bounce "english" is a vertical offset → vy angle — so action→effector and the
angle machinery are tested on a NEW axis, a real port not a relabel.

Entities: ball · my_paddle (left, action-driven, effector) · opponent_paddle (right, tracking policy).
No field. Coords: origin top-left, +x right, +y down (Phase-1 convention).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from core.game import GameCore, Entity, NOOP, FIRE, DOWN, UP


@dataclass
class PongConfig:
    width: float = 200.0
    height: float = 240.0
    paddle_w: float = 5.0
    paddle_h: float = 36.0
    paddle_x_margin: float = 12.0       # paddle centre-x distance from the side wall
    paddle_speed: float = 4.0
    ball_radius: float = 2.5
    ball_speed: float = 3.0
    launch_angle_deg: float = 35.0      # off the horizontal
    max_bounce_angle_deg: float = 60.0  # vertical english at the paddle edge
    opp_speed: float = 3.4              # tracking opponent (< ball so it can be beaten/scored on)
    opp_policy: str = "track"           # "track" (default) | "random" — random = EVAL-ONLY decorrelation
                                        # knob: opponent moves independently of the ball so opp_pos and
                                        # ball_pos are uncorrelated (for the binding-SEPARATION off-diagonal
                                        # test; can't decorrelate a ball-tracker by play). NOT for training.
    max_steps: int = 4000
    substeps: int = 4                   # swept collision (anti-tunnelling), like Breakout


class PongCore(GameCore):
    def __init__(self, cfg: PongConfig = None):
        self.cfg = cfg or PongConfig()
        self.width = self.cfg.width
        self.height = self.cfg.height

    def reset(self, seed: int) -> dict:
        c = self.cfg
        self.rng = np.random.default_rng(int(seed))
        self.bx, self.by = c.width / 2, c.height / 2
        # launch toward a seeded side, angle off horizontal, |v| = ball_speed
        ang = np.deg2rad(c.launch_angle_deg) * (1 if self.rng.random() < 0.5 else -1)
        sgn = 1 if self.rng.random() < 0.5 else -1
        self.bvx = sgn * c.ball_speed * np.cos(ang)
        self.bvy = c.ball_speed * np.sin(ang)
        cy = c.height / 2
        self.my_y = cy; self.opp_y = cy
        self.my_x = c.paddle_x_margin; self.opp_x = c.width - c.paddle_x_margin
        self.score_me = 0; self.score_opp = 0; self.steps = 0; self.done = False
        self.events = []
        return self.info()

    def _paddle_span(self, py):
        h = self.cfg.paddle_h
        return py - h / 2, py + h / 2

    def _bounce_paddle(self, py):
        """vertical english: offset of contact from paddle centre -> outgoing angle (NEW-axis analogue
        of Breakout's horizontal paddle english)."""
        c = self.cfg
        off = np.clip((self.by - py) / (c.paddle_h / 2), -1, 1)
        ang = np.deg2rad(c.max_bounce_angle_deg) * off       # vertical angle
        self.bvx = -np.sign(self.bvx) * c.ball_speed * np.cos(ang)
        self.bvy = c.ball_speed * np.sin(ang)

    def step(self, action: int):
        c = self.cfg; self.events = []
        if self.done:
            return self.info(), 0.0, True
        # my paddle (effector) — VERTICAL
        if action == UP:
            self.my_y -= c.paddle_speed
        elif action == DOWN:
            self.my_y += c.paddle_speed
        self.my_y = float(np.clip(self.my_y, c.paddle_h / 2, c.height - c.paddle_h / 2))
        # opponent — tracking policy (move toward the ball, capped by opp_speed; part of the dynamics).
        # EVAL-ONLY "random" mode: a seeded random walk independent of the ball (decorrelates opp from ball).
        if c.opp_policy == "random":
            self.opp_y += float(self.rng.choice([-1.0, 0.0, 1.0]) * c.opp_speed)
        else:
            dy = self.by - self.opp_y
            self.opp_y += float(np.clip(dy, -c.opp_speed, c.opp_speed))
        self.opp_y = float(np.clip(self.opp_y, c.paddle_h / 2, c.height - c.paddle_h / 2))
        # ball — swept sub-steps
        reward = 0.0
        for _ in range(c.substeps):
            self.bx += self.bvx / c.substeps; self.by += self.bvy / c.substeps
            r = c.ball_radius
            if self.by < r:
                self.by = r; self.bvy = abs(self.bvy); self.events.append("wall_bounce")
            elif self.by > c.height - r:
                self.by = c.height - r; self.bvy = -abs(self.bvy); self.events.append("wall_bounce")
            # paddle collisions (x reaches the paddle plane, ball within the paddle y-span)
            lo, hi = self._paddle_span(self.my_y)
            if self.bvx < 0 and self.bx - r <= self.my_x + c.paddle_w / 2 and lo <= self.by <= hi:
                self.bx = self.my_x + c.paddle_w / 2 + r; self._bounce_paddle(self.my_y); self.events.append("paddle_bounce")
            lo, hi = self._paddle_span(self.opp_y)
            if self.bvx > 0 and self.bx + r >= self.opp_x - c.paddle_w / 2 and lo <= self.by <= hi:
                self.bx = self.opp_x - c.paddle_w / 2 - r; self._bounce_paddle(self.opp_y); self.events.append("opp_bounce")
            # scoring
            if self.bx < 0:
                self.score_opp += 1; reward -= 1.0; self.events.append("opp_point"); self._serve(-1); break
            if self.bx > c.width:
                self.score_me += 1; reward += 1.0; self.events.append("my_point"); self._serve(1); break
        self.steps += 1
        if self.steps >= c.max_steps:
            self.done = True
        return self.info(), reward, self.done

    def _serve(self, toward):
        c = self.cfg
        self.bx, self.by = c.width / 2, c.height / 2
        ang = np.deg2rad(c.launch_angle_deg) * (1 if self.rng.random() < 0.5 else -1)
        self.bvx = toward * c.ball_speed * np.cos(ang); self.bvy = c.ball_speed * np.sin(ang)

    def info(self) -> dict:
        c = self.cfg
        ents = [
            Entity("ball", self.bx, self.by, self.bvx, self.bvy, 2 * c.ball_radius, 2 * c.ball_radius, 255),
            Entity("paddle", self.my_x, self.my_y, 0, 0, c.paddle_w, c.paddle_h, 200, effector=True),
            Entity("opponent", self.opp_x, self.opp_y, 0, 0, c.paddle_w, c.paddle_h, 200),
        ]
        return dict(entities=ents, field=None, score=float(self.score_me - self.score_opp),
                    lives=0, done=self.done, width=c.width, height=c.height, events=list(self.events))
