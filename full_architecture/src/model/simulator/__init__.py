from .core import GameCore, Entity, NOOP, FIRE, UP, DOWN, LEFT, RIGHT
from .pong import PongCore, PongConfig
from .render import Renderer
from .breakout import BreakoutCore_Adapter
from .combat import CombatCore, CombatConfig
from .space_invaders import SpaceInvadersCore, SpaceInvadersConfig
from .pacman import PacmanCore, PacmanConfig
GAMES = {'pong': PongCore, 'breakout': BreakoutCore_Adapter, 'combat': CombatCore,
         'space_invaders': SpaceInvadersCore, 'pacman': PacmanCore}

