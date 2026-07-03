"""
Sim acceptance tests (spec §10): determinism, reflection, speed conservation,
scoring, lives, termination, and bitwise replay. Pure numpy; no gym needed for
the core tests. Run: `python -m pytest tests/ -q` (or `python tests/test_sim.py`).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from breakout_sim.core import (FIRE, LEFT, RIGHT, BreakoutConfig,  # noqa: E402
                               BreakoutCore)
from breakout_sim.env import BreakoutEnv  # noqa: E402
from breakout_sim.policies import RandomPolicy, TrackingPolicy  # noqa: E402
from breakout_sim.record import (EpisodeRecord, record_episode,  # noqa: E402
                                 replay, verify_replay)


def _speed(core):
    return float(np.hypot(core.ball_vx, core.ball_vy))


def test_reset_state():
    core = BreakoutCore(BreakoutConfig())
    info = core.reset(seed=0)
    assert info["lives"] == core.cfg.lives
    assert info["bricks"].sum() == core.cfg.brick_rows * core.cfg.brick_cols
    assert not info["launched"]
    assert info["tick"] == 0


def test_launch_and_speed_conserved():
    core = BreakoutCore(BreakoutConfig())
    core.reset(seed=1)
    core.step(FIRE)
    assert core.launched
    target = core.cfg.ball_speed
    # Run a while; speed magnitude must stay constant through every bounce.
    for _ in range(500):
        core.step(0)
        if core.lives < core.cfg.lives:  # a life was lost -> ball re-parked
            break
        assert abs(_speed(core) - target) < 1e-5, _speed(core)


def test_wall_reflection():
    cfg = BreakoutConfig(brick_rows=0 if False else 6)
    core = BreakoutCore(cfg)
    core.reset(seed=2)
    # Place the ball heading into the left wall, no bricks in the way.
    core.bricks[:] = 0
    core.launched = True
    core.ball_x = 5.0
    core.ball_y = cfg.height / 2
    core.ball_vx = -cfg.ball_speed
    core.ball_vy = 0.0
    core.step(0)
    assert core.ball_vx > 0, "ball should reflect off the left wall"
    assert core.ball_x >= cfg.ball_radius - 1e-6


def test_paddle_english():
    cfg = BreakoutConfig()
    core = BreakoutCore(cfg)
    core.reset(seed=3)
    core.bricks[:] = 0
    core.launched = True
    # Hit the RIGHT part of the paddle -> ball should go up-and-right (vx>0).
    core.paddle_x = cfg.width / 2
    core.ball_x = core.paddle_x + cfg.paddle_width * 0.4
    core.ball_y = cfg.paddle_y - cfg.ball_radius
    core.ball_vx = 0.0
    core.ball_vy = cfg.ball_speed
    core.step(0)
    assert core.ball_vy < 0, "ball must be sent upward by the paddle"
    assert core.ball_vx > 0, "right-side hit must add rightward english"
    assert abs(_speed(core) - cfg.ball_speed) < 1e-5


def test_brick_removal_and_score():
    cfg = BreakoutConfig()
    core = BreakoutCore(cfg)
    core.reset(seed=4)
    n0 = int(core.bricks.sum())
    # Aim the ball straight up into the bottom row of bricks.
    core.launched = True
    col = cfg.brick_cols // 2
    bx0, by0, bx1, by1 = core._brick_rect(cfg.brick_rows - 1, col)
    core.ball_x = (bx0 + bx1) / 2
    core.ball_y = by1 + cfg.ball_radius + 0.1
    core.ball_vx = 0.0
    core.ball_vy = -cfg.ball_speed
    s0 = core.score
    hit = False
    for _ in range(10):
        core.step(0)
        if any(e.startswith("brick_hit") for e in core.events):
            hit = True
            break
    assert hit, "ball should hit a brick"
    assert int(core.bricks.sum()) == n0 - 1, "exactly one brick removed"
    assert core.score > s0, "score should increase"
    assert core.ball_vy > 0, "ball should reflect downward off the brick"


def test_life_loss_and_termination():
    cfg = BreakoutConfig(lives=1)
    core = BreakoutCore(cfg)
    core.reset(seed=5)
    core.launched = True
    core.ball_x = cfg.width / 2
    core.ball_y = cfg.height - 1
    core.ball_vx = 0.0
    core.ball_vy = cfg.ball_speed
    term = False
    for _ in range(20):
        _, _, term, _ = core.step(0)
        if term:
            break
    assert core.lives == 0
    assert term, "0 lives -> terminated"


def test_win_termination():
    cfg = BreakoutConfig(brick_rows=1, brick_cols=1, win_bonus=10.0)
    core = BreakoutCore(cfg)
    core.reset(seed=6)
    core.launched = True
    bx0, by0, bx1, by1 = core._brick_rect(0, 0)
    core.ball_x = (bx0 + bx1) / 2
    core.ball_y = by1 + cfg.ball_radius + 0.1
    core.ball_vx = 0.0
    core.ball_vy = -cfg.ball_speed
    won = False
    for _ in range(10):
        _, r, term, _ = core.step(0)
        if term and core.bricks.sum() == 0:
            won = True
            assert r >= cfg.win_bonus
            break
    assert won, "clearing all bricks should win"


def test_no_tunneling_fast_ball():
    # A very fast ball must still register brick hits (swept collision).
    cfg = BreakoutConfig(ball_speed=20.0, max_substep_disp=1.0)
    core = BreakoutCore(cfg)
    core.reset(seed=7)
    n0 = int(core.bricks.sum())
    core.launched = True
    core.ball_x = cfg.width / 2
    core.ball_y = cfg.brick_top + cfg.brick_region_height + 30
    core.ball_vx = 0.0
    core.ball_vy = -cfg.ball_speed
    for _ in range(30):
        core.step(0)
        if core.bricks.sum() < n0:
            break
    assert int(core.bricks.sum()) < n0, "fast ball must not tunnel through bricks"


def test_determinism_same_seed_same_actions():
    cfg = BreakoutConfig()
    actions = [FIRE] + [RIGHT, RIGHT, 0, LEFT, 0] * 100
    def roll():
        core = BreakoutCore(cfg)
        core.reset(seed=42)
        vecs = []
        for a in actions:
            core.step(a)
            vecs.append(core.state_vector().copy())
        return np.stack(vecs)
    a, b = roll(), roll()
    assert np.array_equal(a, b), "same (seed, actions) must be bitwise identical"


def test_different_seed_differs():
    cfg = BreakoutConfig()
    def roll(seed):
        core = BreakoutCore(cfg)
        core.reset(seed=seed)
        for _ in range(200):
            core.step(FIRE if not core.launched else 0)
        return core.state_vector()
    # Seeds change the launch direction, so trajectories should diverge.
    assert not np.array_equal(roll(0), roll(1))


def test_env_api_and_obs_shape():
    env = BreakoutEnv(BreakoutConfig(), obs_size=84, frame_stack=4, scale_obs=False)
    obs, info = env.reset(seed=0)
    assert obs.shape == (4, 84, 84), obs.shape
    assert obs.dtype == np.uint8
    assert "ball" in info and "paddle" in info and "bricks" in info
    total = 0.0
    for _ in range(300):
        a = env.action_space.sample()
        obs, r, term, trunc, info = env.step(a)
        assert obs.shape == (4, 84, 84)
        total += r
        if term or trunc:
            break
    assert np.isfinite(total)


def test_replay_bitwise_identical():
    cfg = BreakoutConfig()
    env = BreakoutEnv(cfg, scale_obs=False)
    rec = record_episode(env, RandomPolicy(seed=3), seed=11,
                         game_id="t", source="random", max_steps=400)
    assert verify_replay(rec, scale_obs=False), "replay must be deterministic"
    # And round-trips through save/load.
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "rec.npz")
        rec.save(path)
        rec2 = EpisodeRecord.load(path)
    f1 = replay(rec, return_states=False, scale_obs=False)["frames"]
    f2 = replay(rec2, return_states=False, scale_obs=False)["frames"]
    assert np.array_equal(f1, f2), "save/load must preserve the trajectory"


def test_tracking_policy_scores():
    # The heuristic player should actually break bricks (sanity of the env loop).
    cfg = BreakoutConfig(lives=5, max_steps=3000)
    env = BreakoutEnv(cfg, scale_obs=False)
    rec = record_episode(env, TrackingPolicy(seed=0), seed=0,
                         game_id="trk", source="agent:tracking")
    assert rec.total_return > 0, f"tracking policy should score, got {rec.total_return}"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
            passed += 1
        except Exception as e:
            print(f"FAIL  {fn.__name__}: {e!r}")
    print(f"\n{passed}/{len(fns)} passed")
    sys.exit(0 if passed == len(fns) else 1)
