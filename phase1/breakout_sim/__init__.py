"""Deterministic Breakout simulator — data engine + RL env for the Entity-JEPA."""
from .core import (ACTION_MEANINGS, FIRE, LEFT, NOOP, RIGHT, BreakoutConfig,
                   BreakoutCore)
from .env import BreakoutEnv
from .policies import RandomPolicy, TrackingPolicy, make_policy
from .record import EpisodeRecord, record_episode, replay, verify_replay
from .render import Renderer

__all__ = [
    "BreakoutCore", "BreakoutConfig", "BreakoutEnv", "Renderer",
    "RandomPolicy", "TrackingPolicy", "make_policy",
    "EpisodeRecord", "record_episode", "replay", "verify_replay",
    "NOOP", "FIRE", "RIGHT", "LEFT", "ACTION_MEANINGS",
]
