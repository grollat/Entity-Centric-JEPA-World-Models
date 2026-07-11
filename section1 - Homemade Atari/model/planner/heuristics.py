"""
Per-game teacher policies for DATA GENERATION (g.info() is permitted here — this is a data-collection teacher, never
the deployed action). `ADAPT[game]` bundles the action set, the teacher heuristic, a win() scorer, and a maxstep.

All five heuristics are self-contained (read only `info`) — the SI and Pac-Man teachers are simple threat-aware
versions written for the clean rebuild (the old ones pulled in the phase-precheck legacy). Behaviour diversity for
the value learner comes from the rotating ε-exploration the controller adds on top of these deterministic cores.
"""
from __future__ import annotations
import math
from core.game import NOOP, FIRE, DOWN, UP, LEFT, RIGHT


def _ball(info):
    return next((e for e in info["entities"] if e.name == "ball"), None)


def _named(info, nm):
    return next((e for e in info["entities"] if e.name == nm), None)


def pong_heur(g, info, rng):
    """Track the ball's y with the paddle."""
    b = _ball(info); p = _named(info, "paddle")
    if b is None or p is None:
        return NOOP
    return UP if b.y < p.y - 2 else DOWN if b.y > p.y + 2 else NOOP


def bo_heur(g, info, rng):
    """FIRE to serve a stationary ball, else track the ball's x (DOWN→right, UP→left per the breakout mapping)."""
    b = _ball(info); p = _named(info, "paddle")
    if b is None or p is None:
        return FIRE
    if abs(b.vy) < 0.1 and abs(b.vx) < 0.1:
        return FIRE
    return DOWN if b.x > p.x + 1 else UP if b.x < p.x - 1 else NOOP


def combat_heur(g, info, rng):
    """Rotate the tank toward the opponent's bearing; FIRE when aligned."""
    t = _named(info, "tank"); o = _named(info, "opponent")
    if t is None or o is None:
        return int(rng.choice([FIRE, UP]))
    want = math.atan2(o.y - t.y, o.x - t.x); cur = t.heading if t.heading is not None else 0.0
    d = (want - cur + math.pi) % (2 * math.pi) - math.pi
    if abs(d) > 0.35:
        return LEFT if d < 0 else RIGHT
    return FIRE


def si_heur(g, info, rng):
    """Space Invaders (clean): dodge a bomb roughly overhead, else slide under the nearest alien and FIRE."""
    ents = info["entities"]; W = info["width"]
    ship = next((e for e in ents if e.effector), None)
    if ship is None:
        return NOOP
    for b in (e for e in ents if e.name == "bomb"):                 # a bomb descending near our column → sidestep
        if abs(b.x - ship.x) < 0.06 * W and b.y > ship.y * 0.3:
            return LEFT if b.x > ship.x else RIGHT
    aliens = [e for e in ents if e.name == "alien"]
    if not aliens:
        return FIRE
    tgt = min(aliens, key=lambda a: abs(a.x - ship.x))
    if abs(tgt.x - ship.x) < 0.03 * W:
        return FIRE
    return RIGHT if tgt.x > ship.x else LEFT


def pac_heur(g, info, rng):
    """Pac-Man (clean): move to increase distance from the nearest ghost (flee), with ε-exploration for coverage."""
    ents = info["entities"]
    pac = next((e for e in ents if e.effector), None)
    ghosts = [e for e in ents if e.name.startswith("ghost")]
    dirs = {UP: (0, -1), DOWN: (0, 1), LEFT: (-1, 0), RIGHT: (1, 0)}
    if pac is None or not ghosts or rng.random() < 0.25:
        return int(rng.choice([UP, DOWN, LEFT, RIGHT]))
    ng = min(ghosts, key=lambda gh: (gh.x - pac.x) ** 2 + (gh.y - pac.y) ** 2)
    def gain(a):
        dx, dy = dirs[a]; return (pac.x + dx - ng.x) ** 2 + (pac.y + dy - ng.y) ** 2
    return max(dirs, key=gain)


ADAPT = {
    "pong":           dict(acts=[NOOP, UP, DOWN], heur=pong_heur, win=lambda g, i: i["score"] >= 0, maxstep=3000),
    "breakout":       dict(acts=[NOOP, FIRE, DOWN, UP], heur=bo_heur, win=lambda g, i: i["lives"] > 0, maxstep=1500),
    "combat":         dict(acts=[NOOP, FIRE, UP, DOWN, LEFT, RIGHT], heur=combat_heur, win=lambda g, i: i["score"] > 0, maxstep=1200),
    "space_invaders": dict(acts=[NOOP, FIRE, LEFT, RIGHT], heur=si_heur, win=lambda g, i: int(g.alive.sum()) == 0, maxstep=2400),
    "pacman":         dict(acts=[NOOP, UP, DOWN, LEFT, RIGHT], heur=pac_heur, win=lambda g, i: i["score"] >= 300, maxstep=2400),
}
