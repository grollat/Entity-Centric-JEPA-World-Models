"""
Game-agnostic core interface for the unified multi-game engine (Phase 2, Part A).

A game is a plug-in behind ONE common interface so the model + data loaders never fork. The hard rule
is unchanged from Phase 1: the MODEL sees pixels only; the exact symbolic state lives here and is
surfaced through `info()` for eval / probes / reward ONLY.

`info()` returns a GENERIC entity schema (not Breakout-specific keys):
  entities : list[Entity]  — each with position/velocity, render box, an `effector` flag (the
                              action-driven one), and a `name` for eval bookkeeping
  field    : np.ndarray | None  — optional dense grid for many-static-mutable entities (Breakout bricks);
                              None when the game has no field (Pong) — Phase-2 Stage-4 expects the model's
                              field machinery to stand down here.
The shared Renderer draws whatever entities the schema lists, so one renderer serves every game.

Actions reuse the 4-slot Atari layout so the model's action embedding ports unchanged; their MEANING is
per-game (Breakout: RIGHT/LEFT horizontal; Pong: DOWN/UP vertical — the deliberate new-axis stressor).
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np

NOOP, FIRE, DOWN, UP = 0, 1, 2, 3      # slot-compatible with Breakout's NOOP/FIRE/RIGHT/LEFT
LEFT, RIGHT = 4, 5                      # Combat (2D movement) uses these too; num_actions is a per-game config
ACTION_MEANINGS = {NOOP: "NOOP", FIRE: "FIRE", DOWN: "DOWN", UP: "UP", LEFT: "LEFT", RIGHT: "RIGHT"}


@dataclass
class Entity:
    """One rendered object. (x,y) = center in sim units; (w,h) = render box; val = grayscale value
    (matches Phase-1: ball 255, paddle ~200). `effector` marks the action-driven entity."""
    name: str
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    w: float = 4.0
    h: float = 4.0
    val: int = 255
    effector: bool = False
    heading: float = None      # radians; if set, the renderer draws a directional barrel (Combat tanks).
                               # screen coords (+y down): forward = (cos θ, sin θ). Lets the model SEE orientation.
    color: tuple = None        # RGB for the HUMAN render only; grayscale (the model's input) always uses `val`,
                               # so color is never a model cue (keeps the no-appearance-prior discipline).


class GameCore(ABC):
    """reset(seed) -> info ; step(action) -> (info, reward, done) ; info() -> generic schema dict."""
    width: float
    height: float

    @abstractmethod
    def reset(self, seed: int) -> dict: ...

    @abstractmethod
    def step(self, action: int): ...

    @abstractmethod
    def info(self) -> dict:
        """{'entities': [Entity...], 'field': grid|None, 'score': float, 'lives': int,
            'done': bool, 'width': float, 'height': float}"""
        ...
