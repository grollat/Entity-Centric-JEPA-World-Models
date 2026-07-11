"""
Shared GAME-AGNOSTIC renderer — the ONE place pixels get drawn. It turns whatever `game.info()` lists (entities
+ an optional field grid) into an 84×84 frame, exactly the format the Phase-1 model consumes. `game.info()` is the
single source of game state; this is the single source of pixels. Every view — the model's grayscale binder input,
the model's soft-colour proposer input, and the human window — is the SAME render under a different colour policy,
so geometry (incl. the invader/ship sprites) is defined exactly once and the views can never drift apart.

Resolution-independent (sim units → pixels). Colour is a viewing flourish only: grayscale uses each entity's `val`,
so the model's grayscale path never depends on colour.
"""
from __future__ import annotations
import numpy as np

# RGB tint for entities by grayscale value, for human-viewable frames (grayscale uses `val` directly).
def _rgb(val):
    return (int(val), int(val), int(val))

# per-row field palette for the HUMAN render only (classic Breakout brick colors); grayscale stays uniform,
# so the model never sees color — purely a viewing flourish.
FIELD_PALETTE = [(200, 72, 72), (198, 108, 58), (180, 122, 48), (162, 162, 42),
                 (72, 160, 72), (66, 158, 130), (66, 110, 180), (140, 80, 170)]

# Multi-box SPRITE silhouettes, as (dx, dy, fw, fh, shade) fractions of the entity box. Defined ONCE here and drawn
# by every view, so the model sees the same invader/ship silhouette the human does (just in `val`). `shade` (<1)
# darkens a sub-box for the coloured views (e.g. the invader's eyes); the grayscale path ignores it (val only).
ALIEN_PARTS = [(0, 0, 0.62, 0.50, 1.0), (0, -0.26, 0.40, 0.30, 1.0),               # body, head
               (-0.24, -0.50, 0.10, 0.26, 1.0), (0.24, -0.50, 0.10, 0.26, 1.0),    # antennae
               (-0.42, 0.06, 0.18, 0.30, 1.0), (0.42, 0.06, 0.18, 0.30, 1.0),      # side arms
               (-0.26, 0.42, 0.16, 0.30, 1.0), (0.26, 0.42, 0.16, 0.30, 1.0),      # legs
               (-0.15, -0.04, 0.12, 0.18, 0.45), (0.15, -0.04, 0.12, 0.18, 0.45)]  # eyes (shaded)
SHIP_PARTS = [(0, 0.28, 1.00, 0.45, 1.0), (0, -0.05, 0.50, 0.50, 1.0), (0, -0.55, 0.14, 0.60, 1.0)]  # hull, body, cannon
# Pac-Man: a genuinely ROUND filled disc with a wedge mouth that faces its movement direction. The "DISC" sentinel
# tells the renderer to use the circle primitive (`_disc`) instead of the box-silhouette path — clearly a circle.
PACMAN_DISC = "DISC"
# Ghost: rounded dome head + body + three little feet + two eyes (shaded) — a distinct silhouette, not a square.
GHOST_PARTS = [(0, -0.32, 0.50, 0.28, 1.0), (0, -0.06, 0.78, 0.56, 1.0),            # dome head, body
               (-0.28, 0.36, 0.18, 0.24, 1.0), (0.0, 0.36, 0.18, 0.24, 1.0), (0.28, 0.36, 0.18, 0.24, 1.0),  # 3 feet
               (-0.17, -0.10, 0.14, 0.20, 0.40), (0.17, -0.10, 0.14, 0.20, 0.40)]  # eyes (shaded, coloured views)
SPRITES = {"alien": ALIEN_PARTS, "ship": SHIP_PARTS, "pacman": PACMAN_DISC, "ghost": GHOST_PARTS}


MARGIN = 0.05                                                    # frame margin (fraction) so game objects never touch the
#                                                                 frame EDGE — a keypoint pinned to the border was a
#                                                                 spurious slot (breakout paddle/combat opponent near the
#                                                                 bottom). The whole play area is inset by this margin.


class Renderer:
    """One renderer, every game, every view. `colorize(entity, index, shade)->rgb` and `field_colorize(row)->rgb`
    are the COLOUR POLICY for the non-grayscale views: the default is the human window; `render_soft` passes in the
    soft-colour (hue-at-luminance) policy. grayscale=True ignores both and writes each entity's `val`."""

    def __init__(self, game, height=84, width=84, grayscale=True, colorize=None, field_colorize=None):
        self.game = game; self.out_h = height; self.out_w = width; self.grayscale = grayscale
        self.mx = int(round(MARGIN * width)); self.my = int(round(MARGIN * height))   # margin px offset (frame edge guard)
        self.sx = (width - 2 * self.mx) / game.width; self.sy = (height - 2 * self.my) / game.height  # inset scale
        self.colorize = colorize or self._human_color
        self.field_colorize = field_colorize or (lambda r: FIELD_PALETTE[r % len(FIELD_PALETTE)])

    def _human_color(self, e, ei, shade):
        base = e.color or _rgb(e.val)
        return tuple(int(c * shade) for c in base)

    def _box(self, img, cx, cy, w, h, val, rgb):
        x0 = int(np.floor(self.mx + (cx - w / 2) * self.sx)); x1 = int(np.ceil(self.mx + (cx + w / 2) * self.sx))
        y0 = int(np.floor(self.my + (cy - h / 2) * self.sy)); y1 = int(np.ceil(self.my + (cy + h / 2) * self.sy))
        x0 = max(0, min(self.out_w, x0)); x1 = max(0, min(self.out_w, x1))
        y0 = max(0, min(self.out_h, y0)); y1 = max(0, min(self.out_h, y1))
        if x1 > x0 and y1 > y0:
            img[y0:y1, x0:x1] = val if self.grayscale else rgb           # rgb resolved by the colour policy

    def _disc(self, img, cx, cy, r, val, rgb, mouth_dir=None, mouth_half=0.0):
        """Fill a true circle of sim-radius `r` at (cx,cy). If `mouth_dir` is given, cut a wedge of half-angle
        `mouth_half` (radians) centred on that direction → Pac-Man's open mouth facing where it moves. Anti-aliased
        at the rim for a smoother round edge. Same val/rgb convention as `_box` (grayscale writes `val`)."""
        px, py = self.mx + cx * self.sx, self.my + cy * self.sy; pr = r * min(self.sx, self.sy)
        x0 = max(0, int(np.floor(px - pr - 1))); x1 = min(self.out_w, int(np.ceil(px + pr + 1)))
        y0 = max(0, int(np.floor(py - pr - 1))); y1 = min(self.out_h, int(np.ceil(py + pr + 1)))
        if x1 <= x0 or y1 <= y0:
            return
        ys, xs = np.mgrid[y0:y1, x0:x1]; dist = np.hypot(xs - px, ys - py)
        cover = np.clip(pr + 0.5 - dist, 0.0, 1.0)                        # 1 inside, ramps to 0 at the rim (soft edge)
        if mouth_dir is not None and mouth_half > 0:
            ang = np.arctan2(ys - py, xs - px)
            da = np.abs(((ang - mouth_dir + np.pi) % (2 * np.pi)) - np.pi)
            cover = np.where(da < mouth_half, 0.0, cover)                 # carve the mouth wedge
        region = img[y0:y1, x0:x1]; fill = np.array(val if self.grayscale else rgb)
        blended = (region * (1 - cover[..., None] if not self.grayscale else 1 - cover)
                   + fill * (cover[..., None] if not self.grayscale else cover))
        img[y0:y1, x0:x1] = np.where((cover > 0)[..., None] if not self.grayscale else cover > 0,
                                     blended.astype(img.dtype), region)

    def render(self) -> np.ndarray:
        info = self.game.info()
        shape = (self.out_h, self.out_w) if self.grayscale else (self.out_h, self.out_w, 3)
        img = np.zeros(shape, np.uint8)
        field = info.get("field")
        if field is not None:                       # draw a dense field as a grid of cells (game supplies geometry)
            geom = info.get("field_geom")            # (x0,y0,cell_w,cell_h)
            if geom is not None:
                x0, y0, cw, ch = geom
                for (r, c), v in np.ndenumerate(field):
                    if v > 0.5:
                        rgb = None if self.grayscale else self.field_colorize(r)
                        self._box(img, x0 + (c + 0.5) * cw, y0 + (r + 0.5) * ch,
                                  cw * 0.9, ch * 0.82, 120, rgb)          # slight inset → visible brick/cell gaps
        for (dx, dy, dw, dh, dv) in info.get("dots", []) or []:      # small-dot layer (e.g. Pac-Man pellets = FIELD gist)
            self._box(img, dx, dy, dw, dh, int(dv), None if self.grayscale else (min(int(dv) + 130, 255), min(int(dv) + 120, 255), 70))
        for ei, e in enumerate(info["entities"]):
            parts = SPRITES.get(e.name) or SPRITES.get(e.name.rstrip("0123456789"))   # ghost0..3 → ghost sprite
            if parts == "DISC":                      # Pac-Man: a real filled circle with a mouth facing its motion
                rgb = None if self.grayscale else self.colorize(e, ei, 1.0)
                mouth = np.arctan2(e.vy, e.vx) if (abs(e.vx) + abs(e.vy)) > 1e-6 else 0.0
                self._disc(img, e.x, e.y, 0.5 * max(e.w, e.h), e.val, rgb, mouth_dir=mouth, mouth_half=0.45)
                continue
            if parts is not None:                    # recognizable silhouette (same shape in every view)
                for dx, dy, fw, fh, shade in parts:
                    rgb = None if self.grayscale else self.colorize(e, ei, shade)
                    self._box(img, e.x + dx * e.w, e.y + dy * e.h, fw * e.w, fh * e.h, e.val, rgb)
                continue
            rgb = None if self.grayscale else self.colorize(e, ei, 1.0)
            self._box(img, e.x, e.y, e.w, e.h, e.val, rgb)               # plain hull
            if e.heading is not None:                # a little TANK: hull + gun barrel + turret cap
                sz = max(e.w, e.h); cs, sn = np.cos(e.heading), np.sin(e.heading)
                for d in (0.55, 0.85, 1.15):         # stepped gun barrel along heading (the orientation cue)
                    self._box(img, e.x + cs * sz * d, e.y + sn * sz * d, sz * 0.3, sz * 0.3, e.val, rgb)
                cap = None if self.grayscale else self.colorize(e, ei, 0.55)   # turret cap — darker, coloured views only
                self._box(img, e.x, e.y, sz * 0.5, sz * 0.5, e.val, cap)
        return img
