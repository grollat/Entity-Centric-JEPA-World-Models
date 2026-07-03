"""
PHASE 4 Stage 3 — Part B: the OPTIMISTIC CLOSED-LOOP controller (the model plays Space Invaders).

Transplant of the Phase-3 optimistic controller to SI's VERTICAL geometry — the open-loop precision wall that
capped Combat does not exist here (a vertical shot only needs rough horizontal alignment, corrected next frame).
Reactive, no per-step rollout, re-decides every frame from the OBSERVED state, acting on the goal-foveated roles
(identity-free): foveated TARGET = shoot_target (the alien a vertical shot hits), foveated THREAT = dodge_target
(nearest incoming bomb). Optimistic/act-biased: FIRE when roughly aligned in a clear lane (not when a rollout
confirms a kill); dodge dominates fire when a bomb is imminent (survival first); NO deadband/laziness term (the
Phase-3 passivity lesson). Bench vs the dodging baseline (Stage-0 ~69%) and random.

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/si_control.py
"""
from __future__ import annotations
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import GAMES
from sim.core import NOOP, FIRE, LEFT, RIGHT
from field_precheck import dodge_policy, _lane
from foveal_precheck import shoot_target, dodge_target


def _nearest_lane_x(x):
    """nearest x that sits in a clear firing lane (between bunkers) — so a shot doesn't erode the ship's own shield."""
    lanes = np.arange(8, 196, 2.0)
    cand = [lx for lx in lanes if _lane(lx)]
    return min(cand, key=lambda lx: abs(lx - x)) if cand else x


def _bombs(g):
    return [e for e in g.info()["entities"] if e.name == "bomb"]


def _safe(g, x, bombs, horizon=22):
    """is horizontal position x clear of every bomb that will arrive at the ship plane within `horizon` frames?
    bombs fall straight, so a column is unsafe only when a bomb sharing it is close (little time to leave)."""
    for b in bombs:
        tti = (g.cfg.ship_y - b.y) / g.cfg.bomb_speed
        if 0 <= tti <= horizon and abs(b.x - x) < g.cfg.ship_w / 2 + 3:
            return False
    return True


def optimistic_action(g, tau_fire=5.0, dodge=True, noise=0.0, rng=None):
    cfg = g.cfg; bombs = _bombs(g) if dodge else []
    if noise and rng is not None:                                    # mis-focus: imperfect perception of the foveated
        for b in bombs:                                             # target/threat positions (focus quality is load-bearing)
            b.x = b.x + float(rng.normal(0, noise))
    # SURVIVAL FIRST: if my column is about to be hit, commit to the nearest safe column (don't drift back).
    if dodge and not _safe(g, g.px, bombs):
        for d in np.arange(cfg.ship_speed, 120, cfg.ship_speed):
            if g.px - d > cfg.ship_w / 2 and _safe(g, g.px - d, bombs):
                return LEFT
            if g.px + d < cfg.width - cfg.ship_w / 2 and _safe(g, g.px + d, bombs):
                return RIGHT
        return NOOP
    # foveated TARGET with LEADING: aim where the alien WILL be when a vertical shot arrives (it moves ~30px during
    # the bullet's flight, so a straight-up shot misses the fast endgame aliens). Fire only with a clean lane path
    # (firing through a bunker wastes ~6 shots eroding it); the formation's translation brings every column over a
    # lane in time. The intercept is the controller's PREDICTION — the model anticipating the target's motion.
    al = [e for e in g.info()["entities"] if e.name == "alien"]
    if not al:
        return NOOP
    tgt = min(al, key=lambda e: abs(e.x - g.px))                      # nearest alien (leading routes the shot)
    tx = tgt.x + (float(rng.normal(0, noise)) if noise and rng is not None else 0.0)
    ty = tgt.y + (float(rng.normal(0, noise)) if noise and rng is not None else 0.0)
    flight = max(0.0, (cfg.ship_y - ty) / cfg.bullet_speed)
    depl = 1.0 - len(al) / (cfg.rows * cfg.cols)
    vx = cfg.base_speed * (1.0 + cfg.speedup * depl) * g.dir          # observed formation velocity
    intercept = float(np.clip(tx + vx * flight, cfg.ship_w / 2, cfg.width - cfg.ship_w / 2))
    err = intercept - g.px
    if abs(err) > tau_fire:
        nx = g.px + (cfg.ship_speed if err > 0 else -cfg.ship_speed)
        if not dodge or _safe(g, nx, bombs):
            return RIGHT if err > 0 else LEFT                         # close on the intercept (only if the step is safe)
        return NOOP                                                   # else hold in the safe column (no laziness term)
    if g.bullet is None and _lane(g.px):
        return FIRE                                                  # aligned with the predicted intercept + clean lane
    return NOOP


def play(seed, policy, tau_fire=5.0, noise=0.0):
    g = GAMES["space_invaders"](); g.reset(seed); rng = np.random.default_rng(seed); fires = steps = 0; hit = False
    for t in range(2400):
        if policy == "optimistic":
            a = optimistic_action(g, tau_fire, noise=noise, rng=rng)
        elif policy == "dodge":
            a = dodge_policy(g)
        else:
            a = int(rng.choice([LEFT, RIGHT, FIRE, NOOP]))
        fires += int(a == FIRE); steps += 1
        _, _, done = g.step(int(a))
        if done:
            hit = (g.lives == 0); break
    return dict(won=g.alive.sum() == 0, score=g.score_me, steps=steps, fires=fires, hit=g.lives == 0)


def bench(policy, n=40, base=80000, **kw):
    w = sc = st = fi = gh = 0
    for ep in range(n):
        r = play(base + ep, policy, **kw); w += r["won"]; sc += r["score"]; st += r["steps"]; fi += r["fires"]; gh += r["hit"]
    print(f"  {policy:11s}: WON {100*w/n:3.0f}% ({w}/{n})  mean-score {sc/n:4.1f}/24  fires {100*fi/max(st,1):2.0f}%  "
          f"got-hit {100*gh/n:3.0f}%")
    return w / n


if __name__ == "__main__":
    print("=" * 74); print("SI controller bench (40 games)"); print("-" * 74)
    bench("random"); bench("dodge"); bench("optimistic")
    print("\nMIS-FOCUS sweep (perception noise σ on the foveated target/threat — focus quality is load-bearing):")
    for s in (0.0, 3.0, 6.0, 10.0, 16.0):
        print(f"  σ={s:4.1f}px", end="  "); bench("optimistic", n=40, noise=s)
