"""Unit tests for the shared Renderer: output shapes/dtypes for the grayscale (model) and color (human) views.
Runs under pytest OR as a plain script."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from games import GAMES
from core.render import Renderer


def test_grayscale_shape_and_range():
    for name, Cls in GAMES.items():
        g = Cls(); g.reset(0)
        frame = Renderer(g, 84, 84, grayscale=True).render()
        assert frame.shape == (84, 84), f"{name} grayscale shape {frame.shape}"
        assert frame.dtype == np.uint8
        assert 0 <= frame.min() and frame.max() <= 255
        assert frame.max() > 0, f"{name} rendered an all-black frame"


def test_color_shape():
    for name, Cls in GAMES.items():
        g = Cls(); g.reset(0)
        frame = Renderer(g, 84, 84, grayscale=False).render()
        assert frame.shape == (84, 84, 3), f"{name} color shape {frame.shape}"
        assert frame.dtype == np.uint8


def test_resolution_independent():
    for name, Cls in GAMES.items():
        g = Cls(); g.reset(0)
        assert Renderer(g, 128, 160, grayscale=True).render().shape == (128, 160)
        assert Renderer(g, 210, 210, grayscale=False).render().shape == (210, 210, 3)


def test_frame_changes_after_steps():
    # a moving effector/ball should change the pixels over a few steps (sanity: render tracks state)
    from core.game import FIRE
    for name, Cls in GAMES.items():
        g = Cls(); g.reset(0); r = Renderer(g, 84, 84, grayscale=True)
        a = r.render().copy()
        for _ in range(20):
            g.step(FIRE)
        b = r.render()
        assert not np.array_equal(a, b), f"{name} frame never changed over 20 steps"


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn(); print(f"  ok  {fn.__name__}")
    print(f"PASS test_render.py ({len(fns)} tests)")


if __name__ == "__main__":
    _run_all()
