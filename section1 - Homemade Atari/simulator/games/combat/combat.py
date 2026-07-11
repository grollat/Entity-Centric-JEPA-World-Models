"""
CombatCore — game #3 (Phase 3), the REAL Atari-Combat maze duel. Two tanks in a walled maze; each has a
HEADING — you turn (LEFT/RIGHT), drive in the facing direction (UP forward / DOWN reverse), and fire a shell
in the heading direction (FIRE). Pure, deterministic, in the GameCore schema; same playfield/units/render
values as the other games so the shared renderer + frozen model consume it unchanged.

New stressors vs Pong/Breakout (this is the richest portability test):
  • ORIENTATION — the tank has a heading the model must read from PIXELS (rendered as a directional barrel).
    Dynamics are heading-dependent (forward = heading dir; shells fire along the heading) → action effect
    depends on a perceived continuous state, not just position.
  • WALLS (a FIELD) — a static maze blocks tanks and shells. Unlike Pong, Combat HAS a field, so the model's
    field/gated-coupling pathway (rung 3, inert on Pong) should ENGAGE here — a real cross-game field test.
  • VARIABLE ENTITY COUNT — shells spawn on FIRE, despawn on wall/timeout/hit.
  • a maze-navigating second agent.

Render values: tanks 200 (+ barrel), shells 255, walls = field (120 via the shared renderer).
Actions (num_actions=6): NOOP, FIRE, UP=forward, DOWN=reverse, LEFT=turn-left, RIGHT=turn-right.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from core.game import GameCore, Entity, NOOP, FIRE, DOWN, UP, LEFT, RIGHT


@dataclass
class CombatConfig:
    width: float = 200.0
    height: float = 240.0
    cols: int = 10
    rows: int = 12
    tank: float = 12.0
    tank_speed: float = 2.0
    turn_step: float = np.pi / 16     # 32 discrete headings — slower, finer turning (playability)
    shell: float = 4.0
    shell_speed: float = 3.0          # slightly slower shell
    shell_life: int = 70
    fire_cooldown: int = 26
    opp_fire_every: int = 40
    opp_fire_cone: float = 0.35       # enemy fires when |angle-to-player| < cone (default = canonical game)
    opp_standoff: float = 70.0        # enemy holds this range — approaches only when farther (no charging in)
    opp_independent: bool = False     # EVAL-ONLY decorrelation knob: enemy roams with NO player bias (random
                                      # turns, random fire) so player/enemy positions are uncorrelated.
    max_steps: int = 4000
    substeps: int = 4


def _build_maze(rows, cols):
    """A symmetric Combat-style maze (interior wall blocks + brackets near each tank). 1 = wall."""
    m = np.zeros((rows, cols), np.float32)
    def block(r0, r1, c0, c1):
        m[r0:r1 + 1, c0:c1 + 1] = 1
    cmid = cols // 2
    # left "[" bracket near the player; mirror to "]" for the enemy
    for (c, nub) in [(2, 3), (cols - 3, cols - 4)]:
        block(4, 7, c, c)                 # vertical bar
        m[4, nub] = 1; m[7, nub] = 1      # top/bottom nubs
    # center top & bottom blocks + two mid blocks (mirrored)
    block(1, 1, cmid - 1, cmid); block(rows - 2, rows - 2, cmid - 1, cmid)
    m[5, cmid - 2] = 1; m[6, cmid + 1] = 1               # two mid blocks (no full divider — stays traversable)
    return m


class CombatCore(GameCore):
    def __init__(self, cfg: CombatConfig = None):
        self.cfg = cfg or CombatConfig(); self.width = self.cfg.width; self.height = self.cfg.height
        self.maze = _build_maze(self.cfg.rows, self.cfg.cols)
        self.cw = self.cfg.width / self.cfg.cols; self.ch = self.cfg.height / self.cfg.rows

    # ---- wall geometry ----
    def _is_wall(self, x, y):
        c = int(x // self.cw); r = int(y // self.ch)
        return not (0 <= r < self.cfg.rows and 0 <= c < self.cfg.cols) or self.maze[r, c] > 0.5

    def _blocked(self, x, y):
        h = self.cfg.tank / 2
        return any(self._is_wall(x + dx, y + dy) for dx in (-h, h) for dy in (-h, h))

    def _rand_open(self, c0, c1):
        """random OPEN cell-center x,y in column range [c0,c1) (seeded start variation)."""
        cells = [(r, c) for r in range(self.cfg.rows) for c in range(c0, c1) if self.maze[r, c] < 0.5]
        r, c = cells[self.rng.integers(len(cells))]
        return (c + 0.5) * self.cw, (r + 0.5) * self.ch

    def _clamp_in_frame(self, x, y):
        """keep the WHOLE tank (hull + rotating barrel) inside the frame, for ANY heading. The renderer draws the
        barrel out to 1.15·sz + its 0.15·sz half-width = 1.30·sz from the centre (sz = tank); clamping the centre
        to that reach from every edge means no part of the tank can cross the boundary even while rotating in place."""
        c = self.cfg; R = self.reach
        return float(np.clip(x, R, c.width - R)), float(np.clip(y, R, c.height - R))

    def reset(self, seed: int) -> dict:
        c = self.cfg; self.rng = np.random.default_rng(int(seed))
        nθ = int(round(2 * np.pi / c.turn_step))
        self.reach = 1.30 * c.tank + 2.0                                       # barrel half-extent (1.30·tank) +
        # a 2-unit margin so the whole tank stays STRICTLY inside (absorbs the renderer's ceil pixel-rounding)
        self.px, self.py = self._clamp_in_frame(*self._rand_open(0, c.cols // 3 + 1))           # player left third
        self.ex, self.ey = self._clamp_in_frame(*self._rand_open(c.cols - c.cols // 3 - 1, c.cols))  # enemy right
        self.pth = float(self.rng.integers(nθ) * c.turn_step)                   # random heading
        self.eth = float(self.rng.integers(nθ) * c.turn_step)
        self.shells = []; self.pcool = 0; self.ecool = c.opp_fire_every; self.eturn_run = 0; self.eturn_dir = 1.0
        self.score_me = 0; self.score_opp = 0; self.steps = 0; self.done = False; self.events = []
        return self.info()

    def _move(self, x, y, th, sgn, other):
        c = self.cfg; nx = x + np.cos(th) * c.tank_speed * sgn; ny = y + np.sin(th) * c.tank_speed * sgn
        nx, ny = self._clamp_in_frame(nx, ny)                                  # whole tank stays in frame (incl barrel)
        if self._blocked(nx, ny):                                              # wall blocks the move
            return x, y
        if abs(nx - other[0]) < c.tank and abs(ny - other[1]) < c.tank:        # tanks cannot overlap
            return x, y
        return nx, ny

    def _fire(self, x, y, th, owner):
        c = self.cfg; bl = c.tank * 0.6
        self.shells.append(dict(x=x + np.cos(th) * bl, y=y + np.sin(th) * bl,
                                vx=np.cos(th) * c.shell_speed, vy=np.sin(th) * c.shell_speed, owner=owner, life=c.shell_life))

    def step(self, action: int):
        c = self.cfg; self.events = []
        if self.done:
            return self.info(), 0.0, True
        # --- player (effector): turn / drive / fire along heading ---
        if action == LEFT: self.pth -= c.turn_step
        elif action == RIGHT: self.pth += c.turn_step
        elif action == UP: self.px, self.py = self._move(self.px, self.py, self.pth, +1, (self.ex, self.ey))
        elif action == DOWN: self.px, self.py = self._move(self.px, self.py, self.pth, -1, (self.ex, self.ey))
        elif action == FIRE and self.pcool <= 0:
            self._fire(self.px, self.py, self.pth, 0); self.pcool = c.fire_cooldown; self.events.append("my_fire")
        self.pcool -= 1
        # --- enemy AI: ROAM the maze (drive forward; turn when blocked or randomly, biased toward the player);
        # fire when it happens to face the player. Always moving → perceivable + decorrelated from the player. ---
        ang = np.arctan2(self.py - self.ey, self.px - self.ex)
        faced = (ang - self.eth + np.pi) % (2 * np.pi) - np.pi
        nx, ny = self._move(self.ex, self.ey, self.eth, +1, (self.px, self.py))
        bias = 0.0 if c.opp_independent else 0.6        # independent → NO player bias (decorrelated)
        if self.eturn_run > 0:                          # mid turn-run (escaping a pocket)
            self.eth += c.turn_step * self.eturn_dir; self.eturn_run -= 1
        elif (nx, ny) == (self.ex, self.ey):            # blocked → multi-step turn-run to break out
            self.eturn_dir = np.sign(faced) if self.rng.random() < bias else self.rng.choice([-1.0, 1.0])
            self.eturn_run = int(self.rng.integers(4, 10)); self.eth += c.turn_step * self.eturn_dir; self.eturn_run -= 1
        elif self.rng.random() < 0.05:
            self.eth += c.turn_step * self.rng.choice([-1.0, 1.0])
        else:
            self.ex, self.ey = nx, ny
        self.ecool -= 1
        if self.ecool <= 0 and (self.rng.random() < 0.05 if c.opp_independent else abs(faced) < c.opp_fire_cone):
            self._fire(self.ex, self.ey, self.eth, 1); self.ecool = c.opp_fire_every; self.events.append("opp_fire")
        # --- shells: swept move; despawn on wall / out / timeout / hit ---
        reward = 0.0
        for sh in self.shells:
            for _ in range(c.substeps):
                sh["x"] += sh["vx"] / c.substeps; sh["y"] += sh["vy"] / c.substeps
                if self._is_wall(sh["x"], sh["y"]):
                    sh["life"] = 0; break
            sh["life"] -= 1
            tx, ty = (self.ex, self.ey) if sh["owner"] == 0 else (self.px, self.py)
            if abs(sh["x"] - tx) < c.tank / 2 and abs(sh["y"] - ty) < c.tank / 2:
                sh["life"] = 0; self.done = True            # a hit ENDS the game (round over)
                if sh["owner"] == 0: self.score_me += 1; reward += 1.0; self.events.append("my_hit")
                else: self.score_opp += 1; reward -= 1.0; self.events.append("opp_hit")
        self.shells = [s for s in self.shells if s["life"] > 0]
        self.steps += 1
        if self.steps >= c.max_steps: self.done = True
        return self.info(), reward, self.done

    def info(self) -> dict:
        c = self.cfg
        ents = [Entity("tank", self.px, self.py, 0, 0, c.tank, c.tank, 200, effector=True,
                       heading=float(self.pth), color=(95, 205, 95)),                      # player = green
                Entity("opponent", self.ex, self.ey, 0, 0, c.tank, c.tank, 200,
                       heading=float(self.eth), color=(95, 135, 235))]                      # enemy = blue
        for sh in self.shells:
            ents.append(Entity("shell", sh["x"], sh["y"], sh["vx"], sh["vy"], c.shell, c.shell, 255,
                               color=(245, 240, 170)))
        return dict(entities=ents, field=self.maze.copy(), field_geom=(0.0, 0.0, self.cw, self.ch),
                    score=float(self.score_me - self.score_opp), lives=0, done=self.done,
                    width=c.width, height=c.height, events=list(self.events))
