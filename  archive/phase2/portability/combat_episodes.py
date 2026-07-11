"""
Combat episodes for the Phase-3 portability harness: replay CombatCore into frames (T,84,84 uint8) + EVAL-ONLY
true state (the 2 tanks' x,y,heading; shells are variable-count, carried separately) + actions (T,). Random
6-action play (wander/turn/fire) covers the maze; rounds end on a hit (done), so episodes vary in length.
True state is for probes/calibration ONLY — never fed to the model. num_actions = 6.
"""
from __future__ import annotations
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim import CombatCore, Renderer, NOOP, FIRE, UP, DOWN, LEFT, RIGHT
from sim.combat import CombatConfig

TANKS = ["tank", "opponent"]            # always present; shells (name 'shell') are variable-count
# random-play action mix: bias toward driving/turning so the tank covers the maze, with some fire
ACTION_MIX = [UP, UP, UP, LEFT, LEFT, RIGHT, RIGHT, DOWN, FIRE, NOOP]


def episode(seed, max_steps=400, decorrelate=False, turn_rich=False, policy="roam"):
    if decorrelate:
        cfg = CombatConfig(opp_independent=True)                                   # independent enemy (separation gate)
    elif policy == "aim":
        cfg = CombatConfig(opp_fire_every=18, opp_fire_cone=0.25)                   # DATA-gen: aggressive duel opponent
    elif policy == "shoot":
        # CLEAN spawn data: the player fires ONLY when its gun is ready (FIRE spaced >= fire_cooldown apart) so
        # every FIRE action deterministically spawns a shell at t+1 (the hidden cooldown no longer confounds the
        # action→spawn label). Opponent does not fire → ALL spawns are player-attributable. Generic: "agent fires
        # ⇒ projectile appears"; the opponent still moves so the player's shell can reach it (a disappearance/hit).
        cfg = CombatConfig(opp_fire_every=10 ** 9, opp_fire_cone=0.0)
    else:
        cfg = None                                                                # canonical game (default)
    g = CombatCore(cfg)
    g.reset(int(seed)); r = Renderer(g, 84, 84, grayscale=True)
    rng = np.random.default_rng(int(seed))
    frames, tanks, head, acts, shells = [], [], [], [], []
    prev = (g.px, g.py); a_prev = NOOP; run = 0; turn_run = 0; turn_dir = LEFT; my_cool = 0
    for t in range(max_steps):
        frames.append(r.render().copy())
        ent = {e.name: e for e in g.info()["entities"]}
        tanks.append([[ent[n].x, ent[n].y] for n in TANKS])
        head.append([ent[n].heading for n in TANKS])
        shells.append([(e.x, e.y, e.vx, e.vy) for e in g.info()["entities"] if e.name == "shell"])
        moved = (g.px, g.py) != prev
        if a_prev in (UP, DOWN) and not moved:                  # blocked → big reorient to break out
            turn_run = int(rng.integers(4, 10)); turn_dir = int(rng.choice([LEFT, RIGHT])); a = turn_dir; turn_run -= 1; run = 0
        elif turn_run > 0:
            a = turn_dir; turn_run -= 1
        elif run > 0:
            a = UP; run -= 1
        elif policy == "shoot":
            # CLEAN spawn policy: aim at the opponent; FIRE only when the gun is ready (my_cool<=0) so every FIRE
            # truly spawns. Between shots, rotate toward the target / drive so shells fly through open maze.
            pe, oe = ent["tank"], ent["opponent"]
            err = (np.arctan2(oe.y - pe.y, oe.x - pe.x) - pe.heading + np.pi) % (2 * np.pi) - np.pi
            if abs(err) > 0.8 * g.cfg.turn_step:
                a = RIGHT if err > 0 else LEFT
            elif my_cool <= 0:
                a = FIRE; my_cool = g.cfg.fire_cooldown + 1                 # only fire when ready → FIRE⇒spawn
            else:
                a = UP if rng.random() < 0.6 else int(rng.choice([LEFT, RIGHT]))
        elif policy == "aim":
            # ENGAGED COMBAT (less random, hit-rich): rotate toward the opponent, fire when aligned, close/jink
            # otherwise. With an engaged enemy (decorrelate=False → enemy biases toward + fires at the player),
            # shells fly purposefully and my_hit/opp_hit actually occur → representative shooting data.
            pe, oe = ent["tank"], ent["opponent"]
            err = (np.arctan2(oe.y - pe.y, oe.x - pe.x) - pe.heading + np.pi) % (2 * np.pi) - np.pi
            if abs(err) > 0.8 * g.cfg.turn_step:
                a = RIGHT if err > 0 else LEFT
            elif rng.random() < 0.7:
                a = FIRE                                            # aligned → fire (no-op if on cooldown)
            else:
                a = UP if rng.random() < 0.6 else int(rng.choice([LEFT, RIGHT]))
        elif turn_rich:
            # TURN-RICH: alternate short rotation runs (many action-driven-turn ONSETS) with short drives, so the
            # predictor sees plenty of action→Δθ examples (the roam policy below is translation-heavy → turns are
            # rare, starving rotation learning). Still includes translation so action→(translation,rotation) is learnable.
            x = rng.random()
            if x < 0.55: turn_run = int(rng.integers(3, 9)); turn_dir = int(rng.choice([LEFT, RIGHT])); a = turn_dir; turn_run -= 1
            elif x < 0.88: a = UP; run = int(rng.integers(2, 6))     # short drive (frequent switching = many onsets)
            elif x < 0.95: a = FIRE
            else: a = NOOP
        else:
            # EXPLORE-ROAM: long forward runs (sustained translation); multi-step turn-runs only to escape pockets.
            x = rng.random()
            if x < 0.7: a = UP; run = int(rng.integers(8, 20))  # long forward run → cover the maze
            elif x < 0.88: turn_run = int(rng.integers(2, 6)); turn_dir = int(rng.choice([LEFT, RIGHT])); a = turn_dir; turn_run -= 1
            elif x < 0.95: a = FIRE
            else: a = NOOP
        prev = (g.px, g.py); a_prev = a; my_cool -= 1
        _, _, done = g.step(a); acts.append(a)
        if done:
            break
    return (np.array(frames, np.uint8), np.array(tanks, np.float32),
            np.array(head, np.float32), np.array(acts, np.int64), shells)


def load_episodes(n_eps, base_seed=0, max_steps=400, decorrelate=False, turn_rich=False, policy="roam"):
    return [episode(base_seed + i, max_steps, decorrelate, turn_rich, policy) for i in range(n_eps)]


if __name__ == "__main__":
    eps = load_episodes(6)
    lens = [len(f) for f, *_ in eps]
    f, tanks, head, acts, shells = eps[0]
    maxsh = max(max((len(s) for s in sh), default=0) for _, _, _, _, sh in eps)
    print(f"{len(eps)} eps; lengths {lens}; ep0 frames {f.shape} tanks {tanks.shape} head {head.shape}")
    print(f"max shells in any frame: {maxsh}  | frame vals: {sorted(np.unique(f[10]).tolist())}")
