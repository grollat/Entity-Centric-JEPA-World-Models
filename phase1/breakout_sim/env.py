"""
BreakoutEnv — a Gymnasium wrapper around BreakoutCore + Renderer.

  obs  = pixels  (the ONLY thing the model sees)
  info = exact symbolic true state (privileged: eval / reward / debug only)

Outputs a frame-stack of grayscale frames by default so velocity is observable
(motion = differences across channels), matching what the Entity-JEPA consumes:
`(frame_stack, 84, 84)`.

Gymnasium is optional: if it is installed we subclass `gymnasium.Env` and build
real spaces; otherwise we fall back to a tiny stand-in with the same API so the
sim still runs headless.
"""
from __future__ import annotations

from collections import deque
from typing import Optional, Tuple

import numpy as np

from .core import BreakoutConfig, BreakoutCore
from .render import Renderer

try:
    import gymnasium as gym
    from gymnasium import spaces
    _HAS_GYM = True
    _Base = gym.Env
except Exception:  # pragma: no cover - exercised only without gym
    _HAS_GYM = False

    class _Base:  # minimal stand-in
        pass

    class spaces:  # type: ignore
        class Box:
            def __init__(self, low, high, shape, dtype):
                self.low, self.high, self.shape, self.dtype = low, high, shape, dtype

        class Discrete:
            def __init__(self, n):
                self.n = n

            def sample(self):
                return int(np.random.randint(self.n))


class BreakoutEnv(_Base):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 60}

    def __init__(self,
                 config: Optional[BreakoutConfig] = None,
                 obs_size: int = 84,
                 frame_stack: int = 4,
                 grayscale: bool = True,
                 scale_obs: bool = False,
                 frameskip: int = 1,
                 render_size: int = 420):
        self.cfg = config or BreakoutConfig()
        self.core = BreakoutCore(self.cfg)
        self.obs_size = obs_size
        self.frame_stack = frame_stack
        self.grayscale = grayscale
        self.scale_obs = scale_obs
        self.frameskip = max(1, frameskip)

        # Small renderer for the model; large renderer for humans / debugging.
        self._train_renderer = Renderer(self.core, obs_size, obs_size,
                                         grayscale=grayscale)
        self._human_renderer = Renderer(self.core, render_size, render_size,
                                         grayscale=False)
        self._frames: deque = deque(maxlen=frame_stack)

        ch = frame_stack if grayscale else frame_stack * 3
        dtype = np.float32 if scale_obs else np.uint8
        high = 1.0 if scale_obs else 255
        self.observation_space = spaces.Box(low=0, high=high,
                                            shape=(ch, obs_size, obs_size),
                                            dtype=dtype)
        self.action_space = spaces.Discrete(4)

    # ---- helpers ----------------------------------------------------------
    def _frame(self) -> np.ndarray:
        f = self._train_renderer.render()          # (H,W) gray or (H,W,3)
        if self.grayscale:
            f = f[None, ...]                        # (1,H,W)
        else:
            f = np.transpose(f, (2, 0, 1))          # (3,H,W)
        return f

    def _stacked(self) -> np.ndarray:
        obs = np.concatenate(list(self._frames), axis=0)
        if self.scale_obs:
            obs = obs.astype(np.float32) / 255.0
        return obs

    # ---- gym API ----------------------------------------------------------
    def reset(self, *, seed: Optional[int] = None, options=None):
        info = self.core.reset(seed)
        f = self._frame()
        self._frames.clear()
        for _ in range(self.frame_stack):
            self._frames.append(f)
        return self._stacked(), info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        total_reward = 0.0
        terminated = truncated = False
        info: dict = {}
        all_events = []
        for _ in range(self.frameskip):
            info, reward, terminated, truncated = self.core.step(int(action))
            total_reward += reward
            all_events.extend(info["events"])
            if terminated or truncated:
                break
        self._frames.append(self._frame())
        info = dict(info)
        info["events"] = all_events
        return self._stacked(), float(total_reward), terminated, truncated, info

    def render(self):
        return self._human_renderer.render()

    def close(self):
        pass
