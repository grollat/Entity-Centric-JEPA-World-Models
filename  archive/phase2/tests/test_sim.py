"""
Determinism + physics gate for the unified engine — Phase-2 Part A. Pong now; Breakout adapter added
when it's wrapped into the GameCore schema. Run: `python -m pytest phase2/tests/test_sim.py` (from repo
root) or `python -m tests.test_sim` from phase2/.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim import GAMES, PongCore, Renderer, NOOP, FIRE, UP, DOWN


def _rollout(Cls, seed, acts):
    g = Cls(); g.reset(seed); r = Renderer(g, 84, 84, grayscale=True)
    return np.array([(g.step(a), r.render())[1].copy() for a in acts]), g


def test_determinism_all_games():
    """The replay gate, for EVERY game in the unified registry: (seed, actions) -> identical frames."""
    rng = np.random.default_rng(0); acts = [int(rng.choice([NOOP, FIRE, UP, DOWN])) for _ in range(500)]
    for name, Cls in GAMES.items():
        f1, _ = _rollout(Cls, 42, acts); f2, _ = _rollout(Cls, 42, acts); f3, _ = _rollout(Cls, 7, acts)
        assert np.array_equal(f1, f2), f"{name}: same (seed, actions) must give bitwise-identical frames"
        assert not np.array_equal(f1, f3), f"{name}: different seed must differ"


def test_schema_all_games():
    """Every game must speak the generic GameCore schema the shared renderer/loaders consume."""
    for name, Cls in GAMES.items():
        g = Cls(); info = g.reset(3)
        assert info["entities"] and any(e.effector for e in info["entities"]), f"{name}: needs an effector entity"
        assert {e.val for e in info["entities"]} <= {200, 255}, f"{name}: entity values must match the model's"
        for k in ("field", "score", "done", "width", "height"):
            assert k in info, f"{name}: schema missing {k}"


def test_pong_physics():
    rng = np.random.default_rng(1); acts = [int(rng.choice([NOOP, UP, DOWN])) for _ in range(800)]
    g = PongCore(); g.reset(3)
    vals = set(); bounced = scored = 0
    r = Renderer(g, 84, 84, grayscale=True)
    for a in acts:
        info, rew, done = g.step(a)
        vals |= set(np.unique(r.render()).tolist())
        bounced += any("bounce" in e for e in info["events"]); scored += any("point" in e for e in info["events"])
    assert vals <= {0, 200, 255}, "frames must be bg/paddle/ball values the model expects"
    assert bounced > 0 and scored > 0, "ball must bounce off paddles/walls and score"


if __name__ == "__main__":
    test_determinism_all_games(); test_schema_all_games(); test_pong_physics()
    print(f"phase2 sim gate: PASS (determinism+schema for {list(GAMES)} ; pong physics)")
