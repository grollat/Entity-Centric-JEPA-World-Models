"""
FA per-game config — the ONLY game-specific code allowed on the path: (sim, action set, reward, win). Everything
else (perception, field/slot, world model, planner) is shared in full_architecture/ and reads this config. No game
name may appear anywhere else on the model path (grep-enforced).

The role-slot extractor is GENERIC (effector + the salient movers/threats), not a per-game hand list — so "which
entities are slots" is derived, not coded per game.
"""
from __future__ import annotations
import numpy as np
from sim.core import NOOP, FIRE, DOWN, UP, LEFT, RIGHT


def _named(info, nm):
    """Return the first entity named `nm` in the sim's `info` dict, or None if absent.
    info : dict — sim state; only `info["entities"]` (iterable of entities with `.name`) is read here.
    nm   : str — entity name to match against each entity's `.name`.
    returns: the first matching entity object, or None if no entity has that name."""
    return next((e for e in info["entities"] if e.name == nm), None)


# ---- reward: native sim reward + a generic life-loss penalty (a threat-channel source); SI derives from events ----
def _reward(game, info, r, prev_lives):
    """Shape the reward for value learning: SI uses a dense event reward (+ per alien destroyed, − per player hit);
    every other game uses the native sim reward `r` plus a generic −1 life-loss penalty (a threat-channel source
    so the value learns a danger signal). `prev_lives` = the life count BEFORE this step.
    game       : str — game id; only "space_invaders" branches to the dense event reward, all others share the path.
    info       : dict — sim state AFTER the step; reads `info["events"]` (list of event strings, SI) and `info["lives"]` (int, current life count).
    r          : float — native per-step sim reward, returned as-is (or −1) for the non-SI games.
    prev_lives : int — life count BEFORE this step; a drop `info["lives"] < prev_lives` triggers the −1 penalty.
    returns: float — the shaped reward for this step."""
    if game == "space_invaders":
        return 1.0 * info["events"].count("alien_destroyed") - 8.0 * info["events"].count("player_hit")
    if info["lives"] < prev_lives:
        return r - 1.0
    return r


# ---- win criteria (per-game, permitted; heterogeneous — read each vs its own bar) ----
WIN = {
    "pong":           lambda g, i: i["score"] >= 0,          # did not concede on points
    "breakout":       lambda g, i: i["lives"] > 0,           # kept a ball alive
    "combat":         lambda g, i: i["score"] > 0,           # landed >=1 hit
    "space_invaders": lambda g, i: int(g.alive.sum()) == 0,  # cleared the formation
    "pacman":         lambda g, i: (g.pellets.sum() + g.power.sum()) <= 0,  # cleared the pellets
}

ACTIONS = {
    "pong":           [NOOP, UP, DOWN],
    "breakout":       [NOOP, FIRE, DOWN, UP],
    "combat":         [NOOP, FIRE, UP, DOWN, LEFT, RIGHT],
    "space_invaders": [NOOP, FIRE, LEFT, RIGHT],
    "pacman":         [NOOP, UP, DOWN, LEFT, RIGHT],
}

MAXSTEP = {"pong": 3000, "breakout": 1500, "combat": 1200, "space_invaders": 2400, "pacman": 3000}

# world-model foveal ROLE slots. The perception SEED stays PER-GAME (audit: one-seed-for-all FAILED on Breakout;
# per-game seed retained) — a validated perception detail, not the shared model path.
# SI aliens are a FIELD (foveal-attention-over-a-field), NOT slots — the validated phase-4 design (grollat, 2026-07-03:
# "SI was working before"). Only ship(effector)+bomb+bullet are mover SLOTS; the dense alien formation is carried by
# the W3 occupancy field (like bricks/walls). Was NS=7 with 4 alien slots — a config bug that only "worked" on the
# ORACLE seed (the proposer can't individually detect the dense formation; see `phase4/si_frontend.coverage_by_type`).
# UNIFORM 12-slot capacity for the CROSS-GAME model (2026-07-07): one world model trains on all 5 games mixed, so
# every game uses the same slot count. 12 = 1 effector + 11 movers — headroom for combat shells, SI missiles, all 4
# pacman ghosts. Unfilled slots are e_∅ (absent). Was per-game {pong:3,breakout:2,combat:5,SI:3,pacman:5}.
NS = {g: 12 for g in ("pong", "breakout", "combat", "space_invaders", "pacman")}
_ROLES = {  # non-effector entity names to slot (effector is always slot 0); "shell" is a repeated role
    "pong": ["ball", "opponent"],
    "breakout": ["ball"],
    "combat": ["opponent", "shell", "shell", "shell"],
    "space_invaders": ["bomb", "bullet"],          # aliens → occupancy FIELD (W3), not slots
    "pacman": ["ghost0", "ghost1", "ghost2", "ghost3"],
}


def role_slots(info, ns, game=None):
    """foveal-role slots → (pos[ns,2] in [-1,1], present[ns]). effector(0) + the per-game validated roles; repeated
    roles use a stable geometric key (aliens = lowest, shells = nearest).
    info : dict — sim state; reads `info["width"]`,`info["height"]` (int screen dims for normalization) and
           `info["entities"]` (entities with `.name`,`.x`,`.y`,`.effector`).
    ns   : int — number of slots to fill; slot 0 = effector, slots 1..ns-1 = `_ROLES[game][:ns-1]`.
    game : str or None — game id keying `_ROLES` for the non-effector role list; None/unknown → only the effector slot.
    returns: (posn[ns,2] float32 in [-1,1] normalized (x,y) per slot, pres[ns] float32 presence mask 1.0/0.0)."""
    W, H = info["width"], info["height"]; pos = np.zeros((ns, 2), np.float32); pres = np.zeros(ns, np.float32)
    ents = info["entities"]; eff = next((e for e in ents if e.effector), ents[0]); pos[0] = [eff.x, eff.y]; pres[0] = 1.0
    named = {e.name: e for e in ents}
    aliens = sorted([e for e in ents if e.name == "alien"], key=lambda e: -e.y)
    shells = sorted([e for e in ents if e.name == "shell"], key=lambda e: (e.x - eff.x) ** 2 + (e.y - eff.y) ** 2)
    ai = si = 0
    for j, r in enumerate(_ROLES.get(game, [])[: ns - 1]):
        e = (aliens[ai] if ai < len(aliens) else None) if r == "alien" else \
            (shells[si] if si < len(shells) else None) if r == "shell" else named.get(r)
        ai += (r == "alien"); si += (r == "shell")
        if e is not None:
            pos[1 + j] = [e.x, e.y]; pres[1 + j] = 1.0
    from simulator.render import MARGIN as _M                    # match the render's frame margin so GT lines up with perception
    posn = np.stack([pos[:, 0] / W * (2 - 4 * _M) + (2 * _M - 1),
                     pos[:, 1] / H * (2 - 4 * _M) + (2 * _M - 1)], -1).astype(np.float32)
    return posn, pres


def reward(game, info, r, prev_lives):
    """Public reward entry point (thin wrapper over `_reward`) — the ONLY reward on the model path, per-game permitted.
    game       : str — game id, forwarded to `_reward` (selects SI dense-event vs native+life-loss path).
    info       : dict — sim state AFTER the step, forwarded to `_reward` (reads `events`/`lives`).
    r          : float — native per-step sim reward, forwarded to `_reward`.
    prev_lives : int — life count BEFORE this step, forwarded to `_reward` for the life-loss penalty.
    returns: float — the shaped reward from `_reward`."""
    return _reward(game, info, r, prev_lives)
