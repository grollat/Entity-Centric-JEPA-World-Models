"""Unit tests for the game cores: the shared GameCore contract, info() schema, determinism, and action vocab.
Runs under pytest OR as a plain script (`python tests/test_games.py`)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from games import GAMES
from core.game import GameCore, NOOP, FIRE, DOWN, UP, LEFT, RIGHT

EXPECTED = {"pong", "breakout", "combat", "space_invaders", "pacman"}
ACTIONS = [NOOP, FIRE, DOWN, UP, LEFT, RIGHT]


def test_registry():
    assert set(GAMES) == EXPECTED
    for name, Cls in GAMES.items():
        assert issubclass(Cls, GameCore), f"{name} is not a GameCore"


def test_reset_returns_valid_schema():
    for name, Cls in GAMES.items():
        g = Cls(); info = g.reset(0)
        for key in ("entities", "width", "height", "score", "lives", "done"):
            assert key in info, f"{name}.info() missing {key!r}"
        assert len(info["entities"]) >= 1, f"{name} has no entities"
        assert info["width"] > 0 and info["height"] > 0
        assert hasattr(g, "width") and hasattr(g, "height")
        effectors = [e for e in info["entities"] if e.effector]
        assert len(effectors) == 1, f"{name} must have exactly one effector, has {len(effectors)}"


def test_step_contract():
    for name, Cls in GAMES.items():
        g = Cls(); g.reset(0)
        out = g.step(NOOP)
        assert isinstance(out, tuple) and len(out) == 3, f"{name}.step must return (info, reward, done)"
        info, reward, done = out
        assert isinstance(info, dict) and "entities" in info
        assert isinstance(reward, float)
        assert isinstance(done, bool)


def test_every_action_is_safe():
    for name, Cls in GAMES.items():
        g = Cls(); g.reset(1)
        for a in ACTIONS:
            info, r, done = g.step(a)          # no action outside a game's own set should crash
            if done:
                g.reset(2)


def test_determinism():
    rng = np.random.default_rng(123)
    trace = [int(a) for a in rng.integers(0, 6, size=200)]
    for name, Cls in GAMES.items():
        def rollout():
            g = Cls(); g.reset(7); xs = []
            for a in trace:
                info, _, done = g.step(a)
                xs.append([(e.x, e.y) for e in info["entities"]])
                if done:
                    g.reset(7)
            return np.array([p for step in xs for p in step], np.float64)
        a, b = rollout(), rollout()
        assert a.shape == b.shape and np.allclose(a, b), f"{name} is not deterministic for a fixed (seed, trace)"


def test_seed_has_effect():
    # non-degeneracy: the seed must change SOME trajectory across a handful of seeds. (A game whose only
    # stochasticity is a coin flip — e.g. Breakout's launch direction — can coincide for a given pair, so we
    # check that not ALL seeds collapse to one trajectory, rather than that every pair differs.)
    rng = np.random.default_rng(9)
    trace = [int(a) for a in rng.integers(0, 6, size=60)]
    for name, Cls in GAMES.items():
        def rollout(seed):
            g = Cls(); g.reset(seed); xs = []
            for a in trace:
                info, _, done = g.step(a)
                xs.append([(e.x, e.y) for e in info["entities"]])
                if done:
                    g.reset(seed)
            return np.array([p for s in xs for p in s], np.float64).tobytes()
        distinct = {rollout(s) for s in range(8)}
        assert len(distinct) > 1, f"{name} produced one trajectory across 8 seeds — ignores its seed"


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn(); print(f"  ok  {fn.__name__}")
    print(f"PASS test_games.py ({len(fns)} tests)")


if __name__ == "__main__":
    _run_all()
