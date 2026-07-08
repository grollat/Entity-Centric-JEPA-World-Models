"""
Renderer — turn BreakoutCore state into an RGB (or grayscale) frame at any
resolution. Pure numpy (no pygame needed for headless training). Resolution
independence comes from the core being vector-based; we just scale sim units
to pixels.

Small frames (84x84) feed the world model; large frames are for humans.
"""
from __future__ import annotations

import numpy as np

from .core import BreakoutCore

# Colors (RGB)
BG = (0, 0, 0)
PADDLE = (200, 200, 200)
BALL = (255, 255, 255)
WALL = (80, 80, 80)
# A per-row brick palette (top rows warmer), recycled if more rows than colors.
ROW_COLORS = [
    (198, 108, 58), (198, 108, 58),
    (180, 122, 48), (180, 122, 48),
    (66, 158, 66), (66, 158, 66),
    (66, 110, 180), (140, 80, 170),
]


class Renderer:
    def __init__(self, core: BreakoutCore, height: int = 84, width: int = 84,
                 grayscale: bool = False, draw_wall_border: bool = True):
        self.core = core
        self.out_h = height
        self.out_w = width
        self.grayscale = grayscale
        self.draw_wall_border = draw_wall_border
        c = core.cfg
        self.sx = width / c.width    # sim-unit -> pixel scale (x)
        self.sy = height / c.height  # sim-unit -> pixel scale (y)

    def _fill(self, img, x0, y0, x1, y1, color):
        """Fill a sim-space rectangle into the pixel buffer (clamped)."""
        px0 = int(np.floor(x0 * self.sx)); px1 = int(np.ceil(x1 * self.sx))
        py0 = int(np.floor(y0 * self.sy)); py1 = int(np.ceil(y1 * self.sy))
        px0 = max(0, min(self.out_w, px0)); px1 = max(0, min(self.out_w, px1))
        py0 = max(0, min(self.out_h, py0)); py1 = max(0, min(self.out_h, py1))
        if px1 > px0 and py1 > py0:
            img[py0:py1, px0:px1] = color

    def render(self) -> np.ndarray:
        core = self.core
        c = core.cfg
        img = np.zeros((self.out_h, self.out_w, 3), dtype=np.uint8)
        img[:] = BG

        if self.draw_wall_border:
            # Thin top/side walls for visual grounding (1 px).
            img[0, :] = WALL
            img[:, 0] = WALL
            img[:, -1] = WALL

        # Bricks
        for r in range(c.brick_rows):
            color = ROW_COLORS[r % len(ROW_COLORS)]
            for col in range(c.brick_cols):
                if core.bricks[r, col]:
                    bx0, by0, bx1, by1 = core._brick_rect(r, col)
                    self._fill(img, bx0, by0, bx1, by1, color)

        # Paddle
        half = c.paddle_width / 2.0
        self._fill(img, core.paddle_x - half, c.paddle_y,
                   core.paddle_x + half, c.paddle_y + c.paddle_height, PADDLE)

        # Ball (square of side 2r, matching the AABB collider)
        r = c.ball_radius
        self._fill(img, core.ball_x - r, core.ball_y - r,
                   core.ball_x + r, core.ball_y + r, BALL)

        if self.grayscale:
            # ITU-R 601 luma, kept as (H, W) uint8.
            gray = (0.299 * img[..., 0] + 0.587 * img[..., 1]
                    + 0.114 * img[..., 2]).astype(np.uint8)
            return gray
        return img
