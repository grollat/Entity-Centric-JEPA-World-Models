"""
PacmanCore — game #5 (Phase 5). Value-based attention selection under GENUINE competition, in a MAZE, with
dynamic role-reversal — the regime Space Invaders could not supply.

What it forces (vs the earlier games):
  • COMPETITION — 4 ghosts of differential, time-varying threat compete for a scarce slot budget.
  • MAZE TOPOLOGY — "near" is graph distance, not Euclidean; a ghost behind a wall is not a threat. The
    world-model rollout (which respects corridors) supplies this for free; no maze-graph code.
  • ROLE-REVERSAL — a power-pellet flips ghosts threat→prey (a frightened ghost rolled forward yields +200 if
    eaten = target, not −life = threat) — the case the counterfactual-reward objective was built for.

The FIELD/SLOT hybrid: the ~pellets are the FIELD (occupancy grid, never per-pellet slots); the 4 ghosts +
Pac-Man are the few high-value SLOTS; power-pellets are a small set of special high-value cells. Only the sim +
action set + reward are game-specific — the model path is shared with the other four games.

Actions (grid movement): NOOP + UP/DOWN/LEFT/RIGHT. Reward: pellet +10, power-pellet +50, ghost-eaten +200,
fruit +100, caught −100 (lose a life). Win = all pellets cleared; lose = lives exhausted.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from core.game import GameCore, Entity, NOOP, FIRE, DOWN, UP, LEFT, RIGHT

_DIRS = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1)}
_REV = {UP: DOWN, DOWN: UP, LEFT: RIGHT, RIGHT: LEFT}


@dataclass
class PacmanConfig:
    width: float = 84.0
    height: float = 84.0
    rows: int = 9                    # coarser maze → bigger cells (~7–9px) so the sprites are resolvable at 84px
    cols: int = 11
    pac_speed: float = 0.16          # cells per step (glide between cell centres)
    ghost_speed: float = 0.135       # slightly slower than Pac-Man → beatable
    fright_speed: float = 0.09       # frightened ghosts crawl
    fright_time: int = 90            # steps a power-pellet frightens the ghosts
    ghost_rand: float = 0.25         # per-decision chance a ghost takes a RANDOM legal turn instead of chasing. With
    #                                  deterministic targeting two ghosts can slip onto the IDENTICAL min-distance path
    #                                  (one hides exactly behind the other, occluded for the whole episode → that ghost
    #                                  is invisible in the pixels and unlearnable). The random turn de-syncs them while
    #                                  keeping chase behaviour on ~¾ of moves.
    lives: int = 3
    max_steps: int = 3000
    num_actions: int = 6


def _build_maze(R, C):
    """pillar maze: border walls + interior pillars at even/even cells → a fully-connected corridor grid with
    junctions everywhere (topology stress-test without an authored maze). Returns (maze[1=wall], home cells set)."""
    m = np.zeros((R, C), np.float32)
    m[0, :] = m[-1, :] = m[:, 0] = m[:, -1] = 1.0
    for r in range(2, R - 1, 2):
        for c in range(2, C - 1, 2):
            m[r, c] = 1.0
    cr, cc = R // 2, C // 2                                        # central ghost home (open 1×3), no pillar there
    m[cr, cc - 1] = m[cr, cc] = m[cr, cc + 1] = 0.0
    home = {(cr, cc - 1), (cr, cc), (cr, cc + 1)}
    return m, (cr, cc), home


class _Agent:
    __slots__ = ("r", "c", "tr", "tc", "p", "dir", "kind", "fr_index")
    def __init__(self, r, c, kind):
        self.r = self.tr = r; self.c = self.tc = c; self.p = 0.0; self.dir = None; self.kind = kind; self.fr_index = 0

    def pos(self):                                                # continuous (row,col) for rendering
        return self.r + (self.tr - self.r) * self.p, self.c + (self.tc - self.c) * self.p


class PacmanCore(GameCore):
    def __init__(self, cfg: PacmanConfig = None):
        self.cfg = cfg or PacmanConfig(); self.width = self.cfg.width; self.height = self.cfg.height
        self.maze, self.homecell, self.home = _build_maze(self.cfg.rows, self.cfg.cols)
        self.cw = self.cfg.width / self.cfg.cols; self.ch = self.cfg.height / self.cfg.rows

    def _open(self, r, c, d):
        dr, dc = _DIRS[d]; nr, nc = r + dr, c + dc
        return 0 <= nr < self.cfg.rows and 0 <= nc < self.cfg.cols and self.maze[nr, nc] < 0.5

    def _to_xy(self, r, c):
        return (c + 0.5) * self.cw, (r + 0.5) * self.ch

    def reset(self, seed: int) -> dict:
        c = self.cfg; self.rng = np.random.default_rng(int(seed)); self.steps = 0; self.done = False
        self.score = 0; self.lives = c.lives; self.events = []; self.fright = 0
        # pellets in every open cell except the ghost home; power-pellets at the 4 near-corners
        self.pellets = (self.maze < 0.5).astype(np.float32)
        for (r, cc) in self.home:
            self.pellets[r, cc] = 0.0
        self.power = np.zeros_like(self.pellets)
        for (r, cc) in [(1, 1), (1, c.cols - 2), (c.rows - 2, 1), (c.rows - 2, c.cols - 2)]:
            self.power[r, cc] = 1.0; self.pellets[r, cc] = 0.0
        self.n_pellets0 = int(self.pellets.sum() + self.power.sum())
        # Pac-Man bottom-centre; 4 ghosts in/near the home
        self.pac = _Agent(c.rows - 2, c.cols // 2, "pac"); self.pac.dir = LEFT; self.want = LEFT
        hr, hc = self.homecell
        self.ghosts = [_Agent(hr, hc - 1, "g0"), _Agent(hr, hc, "g1"), _Agent(hr, hc + 1, "g2"), _Agent(hr - 1, hc, "g3")]
        for i, g in enumerate(self.ghosts):
            g.dir = self.rng.choice([UP, DOWN, LEFT, RIGHT]); g.fr_index = i
        self.fruit = None; self.fruit_spawned = False
        return self.info()

    # ---------------------------------------------------------------- movement
    def _pac_choose(self):
        r, c = self.pac.r, self.pac.c
        for d in (self.want, self.pac.dir):                       # buffered turn, else continue
            if d is not None and self._open(r, c, d):
                self.pac.dir = d; dr, dc = _DIRS[d]; self.pac.tr, self.pac.tc = r + dr, c + dc; return
        self.pac.tr, self.pac.tc = r, c; self.pac.dir = None      # stuck at a wall

    def _ghost_choose(self, g):
        r, c = g.r, g.c
        opts = [d for d in _DIRS if self._open(r, c, d) and (g.dir is None or d != _REV[g.dir])]
        if not opts:
            opts = [d for d in _DIRS if self._open(r, c, d)] or [g.dir]
        pr, pc = self.pac.r, self.pac.c
        if self.rng.random() < self.cfg.ghost_rand:              # RANDOM turn → de-sync ghosts locked onto one path
            d = opts[int(self.rng.integers(len(opts)))]
        elif self.fright > 0:                                     # frightened → flee (maximize distance), a bit random
            d = max(opts, key=lambda d: abs(r + _DIRS[d][0] - pr) + abs(c + _DIRS[d][1] - pc) + 0.3 * self.rng.random())
        else:                                                     # per-ghost differential target (aggressor/ambush/…)
            tr, tc = pr, pc
            if g.fr_index == 1:                                   # ambush 2 cells ahead of Pac-Man's heading
                pdr, pdc = _DIRS.get(self.pac.dir, (0, 0)); tr, tc = pr + 2 * pdr, pc + 2 * pdc
            elif g.fr_index == 3 and abs(r - pr) + abs(c - pc) < 4:  # shy: scatter to a corner when close
                tr, tc = 1, 1
            d = min(opts, key=lambda d: abs(r + _DIRS[d][0] - tr) + abs(c + _DIRS[d][1] - tc) + 0.2 * self.rng.random())
        g.dir = d; dr, dc = _DIRS[d]; g.tr, g.tc = r + dr, c + dc

    def _advance(self, ag, speed):
        ag.p += speed
        if ag.p >= 1.0:
            ag.r, ag.c = ag.tr, ag.tc; ag.p = 0.0; return True
        return False

    def _eat_at(self, r, c):
        if self.pellets[r, c] > 0:
            self.pellets[r, c] = 0.0; self.score += 10; self.events.append("pellet"); return 10.0
        if self.power[r, c] > 0:
            self.power[r, c] = 0.0; self.fright = self.cfg.fright_time; self.score += 50; self.events.append("power"); return 50.0
        if self.fruit is not None and (r, c) == self.fruit:
            self.fruit = None; self.score += 100; self.events.append("fruit"); return 100.0
        return 0.0

    def _reset_positions(self):
        c = self.cfg; self.pac = _Agent(c.rows - 2, c.cols // 2, "pac"); self.pac.dir = LEFT; self.want = LEFT
        hr, hc = self.homecell
        for i, g in enumerate(self.ghosts):
            g.r = g.tr = hr + (0 if i < 3 else -1); g.c = g.tc = hc + (i - 1 if i < 3 else 0)
            g.p = 0.0; g.dir = self.rng.choice([UP, DOWN, LEFT, RIGHT])
        self.fright = 0

    def step(self, action: int):
        if self.done:
            return self.info(), 0.0, True
        c = self.cfg; self.events = []; self.steps += 1; reward = 0.0
        if action in _DIRS:
            self.want = action
        # Pac-Man
        if self.pac.dir is None or self.pac.p == 0.0:
            self._pac_choose()
        if self._advance(self.pac, c.pac_speed):
            reward += self._eat_at(self.pac.r, self.pac.c); self._pac_choose()
        # ghosts
        gs = c.fright_speed if self.fright > 0 else c.ghost_speed
        for g in self.ghosts:
            if g.dir is None or g.p == 0.0:
                self._ghost_choose(g)
            if self._advance(g, gs):
                self._ghost_choose(g)
        if self.fright > 0:
            self.fright -= 1
        # collisions (cell proximity)
        pr, pc = self.pac.pos()
        for g in self.ghosts:
            gr, gc = g.pos()
            if abs(pr - gr) < 0.5 and abs(pc - gc) < 0.5:
                if self.fright > 0:
                    hr, hc = self.homecell; g.r = g.tr = hr; g.c = g.tc = hc; g.p = 0.0; g.dir = UP
                    reward += 200.0; self.score += 200; self.events.append("ghost_eaten")
                else:
                    self.lives -= 1; reward -= 100.0; self.events.append("caught")
                    if self.lives <= 0:
                        self.done = True; return self.info(), reward, True
                    self._reset_positions(); break
        # fruit: spawn once, midway through the pellets
        if not self.fruit_spawned and self.pellets.sum() < self.n_pellets0 * 0.5:
            self.fruit = self.homecell; self.fruit_spawned = True
        if self.pellets.sum() + self.power.sum() <= 0:            # WIN
            self.done = True
        if self.steps >= c.max_steps:
            self.done = True
        return self.info(), reward, self.done

    def info(self) -> dict:
        c = self.cfg
        pr, pc = self.pac.pos(); px, py = self._to_xy(pr, pc)
        pdr, pdc = _DIRS.get(self.pac.dir, (0, -1))
        ents = [Entity("pacman", px, py, self.cfg.pac_speed * self.cw * pdc, self.cfg.pac_speed * self.ch * pdr,
                        self.cw * 0.9, self.ch * 0.9, 230, effector=True, color=(250, 220, 60))]
        gcol = [(235, 90, 80), (245, 170, 210), (110, 220, 235), (245, 175, 90)]   # 4 distinct ghosts (human view only)
        for i, g in enumerate(self.ghosts):
            gr, gc = g.pos(); gx, gy = self._to_xy(gr, gc)
            frightened = self.fright > 0
            ents.append(Entity(f"ghost{i}", gx, gy, 0, 0, self.cw * 0.9, self.ch * 0.9,
                               150 if frightened else 200, color=(120, 120, 250) if frightened else gcol[i]))
        if self.fruit is not None:
            fx, fy = self._to_xy(*self.fruit)
            ents.append(Entity("fruit", fx, fy, 0, 0, self.cw * 0.6, self.ch * 0.6, 255, color=(255, 60, 60)))
        # pellets rendered as a small-dot layer (the FIELD gist); walls in `field`
        dots = []
        pr_, pc_ = np.where(self.pellets > 0)
        for r, cc in zip(pr_, pc_):
            x, y = self._to_xy(r, cc); dots.append((x, y, self.cw * 0.14, self.ch * 0.14, 90))     # small dots = field
        pw_r, pw_c = np.where(self.power > 0)
        for r, cc in zip(pw_r, pw_c):
            x, y = self._to_xy(r, cc); dots.append((x, y, self.cw * 0.36, self.ch * 0.36, 110))     # bigger = power
        return dict(entities=ents, field=self.maze.copy(), field_geom=(0.0, 0.0, self.cw, self.ch), dots=dots,
                    pellet_grid=self.pellets.copy(), score=float(self.score), lives=int(self.lives), done=self.done,
                    width=c.width, height=c.height, events=list(self.events))
