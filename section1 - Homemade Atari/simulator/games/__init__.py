"""Game registry — every game behind the shared GameCore interface, keyed by name.

    from games import GAMES
    g = GAMES["pacman"]()      # -> a GameCore; g.reset(seed); g.step(action); g.info()
"""
from .pong import PongCore, PongConfig
from .breakout import BreakoutCore, BreakoutConfig
from .combat import CombatCore, CombatConfig
from .space_invaders import SpaceInvadersCore, SpaceInvadersConfig
from .pacman import PacmanCore, PacmanConfig

GAMES = {
    "pong": PongCore,
    "breakout": BreakoutCore,
    "combat": CombatCore,
    "space_invaders": SpaceInvadersCore,
    "pacman": PacmanCore,
}

__all__ = ["GAMES", "PongCore", "PongConfig", "BreakoutCore", "BreakoutConfig",
           "CombatCore", "CombatConfig", "SpaceInvadersCore", "SpaceInvadersConfig",
           "PacmanCore", "PacmanConfig"]
