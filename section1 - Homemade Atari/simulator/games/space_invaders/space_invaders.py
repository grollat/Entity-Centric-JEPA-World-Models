"""
Space Invaders — home-grown, in the shared sim engine, matching the GameCore API (reset/step/info) so the
Phase-0 front-end and the world model read it UNCHANGED. This sim + the value's terminal win/lose are the ONLY
game-specific code permitted (Phase-4 anti-scaffold discipline).

What it stresses (new vs Combat): a ~30–55-alien FORMATION that moves in LOCKSTEP (translate, step down at the
edge, speed up as it depletes) — far past the slot budget, near-identical aliens → the forced-capability test is
"formation = dynamic FIELD with salient-alien promotion", not 40 slots. Plus destructible shields (degrading
field), two projectile populations (bullets up / bombs down). Axis-aligned ⇒ no heading (M2 pose OFF).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from core.game import GameCore, Entity, NOOP, FIRE, LEFT, RIGHT


@dataclass
class SpaceInvadersConfig:
    width: float = 200.0; height: float = 240.0
    rows: int = 4; cols: int = 6
    aw: float = 10.0; ah: float = 9.0; gap_x: float = 18.0; gap_y: float = 16.0   # aliens: small, squarish, DIM
    fx0: float = 34.0; fy0: float = 26.0
    base_speed: float = 0.9; step_down: float = 6.0; speedup: float = 0.6   # depletion speed-up (was 2.0 = unwinnable)
    ship_y: float = 222.0; ship_w: float = 22.0; ship_h: float = 7.0; ship_speed: float = 4.0   # ship: wide, flat, BRIGHT
    lives: int = 3                                                          # classic SI — one bomb hit ≠ game over
    bullet_speed: float = 8.0; bomb_speed: float = 2.6; bomb_every: int = 48
    shield_x0: float = 22.0; shield_y: float = 186.0; shield_cell: float = 7.0; shield_rows: int = 2; shield_cols: int = 22
    max_steps: int = 2400; num_actions: int = 6


class SpaceInvadersCore(GameCore):
    """reset(seed)->info; step(action)->(info,reward,done). Actions: NOOP/FIRE/LEFT/RIGHT (axis-aligned)."""

    def __init__(self, cfg: SpaceInvadersConfig = None):
        self.cfg = cfg or SpaceInvadersConfig(); self.width = self.cfg.width; self.height = self.cfg.height

    def reset(self, seed: int):
        c = self.cfg; self.rng = np.random.default_rng(int(seed))
        self.alive = np.ones((c.rows, c.cols), bool)
        self.fx = 0.0; self.fy = 0.0; self.dir = 1
        self.px = c.width / 2.0; self.bullet = None; self.bombs = []
        self.shield = np.zeros((c.shield_rows, c.shield_cols), bool)   # 3 BUNKERS with lanes between (shoot through gaps)
        for s in (2, 10, 18):
            self.shield[:, s:s + 3] = True
        self.score_me = 0; self.lives = c.lives; self.done = False; self.steps = 0; self.events = []
        return self.info()

    def _axy(self, r, cc):
        c = self.cfg; return (c.fx0 + self.fx + cc * c.gap_x, c.fy0 + self.fy + r * c.gap_y)

    def _alive_xy(self):
        return [self._axy(r, cc) for r in range(self.cfg.rows) for cc in range(self.cfg.cols) if self.alive[r, cc]]

    def step(self, action: int):
        c = self.cfg; self.events = []
        if self.done:
            return self.info(), 0.0, True
        a = int(action)
        if a == LEFT:
            self.px = max(c.ship_w / 2, self.px - c.ship_speed)
        elif a == RIGHT:
            self.px = min(c.width - c.ship_w / 2, self.px + c.ship_speed)
        elif a == FIRE and self.bullet is None:
            self.bullet = [self.px, c.ship_y - c.ship_h]
        # formation: lockstep translate, speed up as depleted, step down + reverse at the edge
        n = int(self.alive.sum()); tot = c.rows * c.cols
        speed = c.base_speed * (1 + c.speedup * (tot - n) / tot)
        self.fx += speed * self.dir
        xs = [p[0] for p in self._alive_xy()]
        if xs and (max(xs) > c.width - c.aw / 2 or min(xs) < c.aw / 2):
            self.dir *= -1; self.fy += c.step_down; self.fx += speed * self.dir   # reverse + step down + unstick
        # player bullet
        if self.bullet is not None:
            self.bullet[1] -= c.bullet_speed
            if self._bullet_hit() or self.bullet[1] < 0:
                self.bullet = None
        # alien bombs: a front-row alien drops periodically
        if self.steps % c.bomb_every == 0 and n > 0:
            col = int(self.rng.integers(c.cols)); ra = [r for r in range(c.rows) if self.alive[r, col]]
            if ra:
                x, y = self._axy(max(ra), col); self.bombs.append([x, y])
        for b in self.bombs:
            b[1] += c.bomb_speed
        self._bomb_hits(); self.bombs = [b for b in self.bombs if b[1] < c.height]
        self.steps += 1
        # terminal
        if self.alive.sum() == 0:
            self.done = True                                          # WIN: formation cleared
        ays = [p[1] for p in self._alive_xy()]
        if ays and max(ays) > c.ship_y - 12:
            self.done = True; self.lives = 0                          # LOSE: aliens reached the bottom
        if self.steps >= c.max_steps:
            self.done = True
        return self.info(), 0.0, self.done

    def _bullet_hit(self):
        c = self.cfg; bx, by = self.bullet
        for r in range(c.rows):
            for cc in range(c.cols):
                if self.alive[r, cc]:
                    ax, ay = self._axy(r, cc)
                    if abs(bx - ax) < c.aw / 2 + 1 and abs(by - ay) < c.ah / 2 + 1:
                        self.alive[r, cc] = False; self.score_me += 1; self.events.append("alien_destroyed"); return True
        return self._erode(bx, by)

    def _bomb_hits(self):
        c = self.cfg
        for b in list(self.bombs):
            bx, by = b
            if abs(bx - self.px) < c.ship_w / 2 and abs(by - c.ship_y) < c.ship_h / 2 + 1:
                self.lives -= 1; self.events.append("player_hit"); self.bombs.remove(b)   # lose a life; game over at 0
                if self.lives <= 0:
                    self.done = True
            elif self._erode(bx, by):
                self.bombs.remove(b)

    def _erode(self, x, y):
        c = self.cfg; cx = int((x - c.shield_x0) // c.shield_cell); cy = int((y - c.shield_y) // c.shield_cell)
        if 0 <= cy < c.shield_rows and 0 <= cx < c.shield_cols and self.shield[cy, cx]:
            self.shield[cy, cx] = False; self.events.append("shield_erode"); return True
        return False

    def info(self) -> dict:
        # DISTINCT grayscale values (the model's binder reads grayscale) so ship vs alien vs projectiles never alias:
        c = self.cfg
        # ship val 220 (not 255): at max luminance green desaturates to WHITE → zero chroma → invisible to the
        # proposer's chroma channel when static. 220 keeps green saturated (chroma ~168, ≈ the alien's) so the ship
        # is detectable even on still frames, while staying distinct in grayscale (bullet 235 > ship 220 > bomb 185).
        ents = [Entity("ship", self.px, c.ship_y, c.ship_w, c.ship_h, val=220, effector=True, color=(95, 210, 110))]   # bright green
        for r in range(c.rows):
            for cc in range(c.cols):
                if self.alive[r, cc]:
                    x, y = self._axy(r, cc); ents.append(Entity("alien", x, y, c.aw, c.ah, val=140, color=(178, 96, 214)))   # dim, violet
        if self.bullet is not None:
            ents.append(Entity("bullet", self.bullet[0], self.bullet[1], 2.5, 8.0, val=235, color=(240, 222, 92)))    # thin, bright amber
        for b in self.bombs:
            ents.append(Entity("bomb", b[0], b[1], 3.5, 6.0, val=185, color=(228, 84, 70)))                           # squat, mid red
        return dict(entities=ents, field=self.shield.copy(),
                    field_geom=(c.shield_x0, c.shield_y, c.shield_cell, c.shield_cell),
                    score=float(self.score_me), lives=self.lives, done=self.done, width=c.width, height=c.height, events=self.events)
