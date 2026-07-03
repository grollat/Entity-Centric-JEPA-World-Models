"""
Stage-0 soft-colour test bed. Two things:
  (1) luminance-CONTROLLED colour utilities — make a soft (low/moderate-saturation) colour at a hue with a
      MEASURED Rec.709 luminance, so we can render an entity isoluminant with the field (the decisive M1 test).
  (2) a soft-colour render for the games (entity name → hue; luminance from the entity's grayscale `val`),
      plus a synthetic controlled-clip generator for the isoluminant / colour-blindness gates.

Rec.709 luminance L = 0.2126 R + 0.7152 G + 0.0722 B — the magno/luminance channel; magno must be BLIND to a
pure-chroma (isoluminant) difference. Soft colour (not cartoon-pure) forces the chromatic channel to do real work.
"""
from __future__ import annotations
import colorsys
import numpy as np

W709 = np.array([0.2126, 0.7152, 0.0722])


def luminance(rgb):
    """Rec.709 luminance of an RGB array (...,3) in [0,255] → [0,255]."""
    return (np.asarray(rgb, np.float32) * W709).sum(-1)


def color_at_luminance(hue, sat, L_target):
    """soft RGB (uint8) at `hue`,`sat` scaled to hit Rec.709 luminance L_target∈[0,255]. Hue preserved; if the
    target is unreachable for that hue at this saturation, saturation is reduced until it is (luminance is the
    invariant we control). Returns (rgb_uint8, achieved_luminance)."""
    for s in np.linspace(sat, 0.0, 12):
        r, g, b = colorsys.hsv_to_rgb(hue % 1.0, float(s), 1.0)
        c = np.array([r, g, b]); lum_unit = float((c * W709).sum())
        if lum_unit < 1e-6:
            continue
        k = (L_target / 255.0) / lum_unit
        rgb = c * k
        if rgb.max() <= 1.0 + 1e-6:                     # reachable without clipping (luminance preserved exactly)
            out = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
            return tuple(int(v) for v in out), float(luminance(out))
    # fallback: gray at the target luminance (sat→0)
    v = int(np.clip(L_target, 0, 255)); return (v, v, v), float(v)


# ---- synthetic controlled clips for the gates (cleanest, fully measured) ----
def moving_box_clip(T=12, size=84, box=8, L_field=80.0, L_box=80.0, hue_field=0.33, hue_box=0.62,
                    sat=0.55, vx=4.0, vy=2.0, x0=18.0, y0=30.0):
    """A box of hue_box translating over a uniform field of hue_field. L_box==L_field ⇒ ISOLUMINANT (the box
    differs from the field ONLY in chroma). Returns (frames RGB uint8 (T,H,W,3), box_centres (T,2), Ls dict)."""
    c_field, Lf = color_at_luminance(hue_field, sat, L_field)
    c_box, Lb = color_at_luminance(hue_box, sat, L_box)
    frames = np.zeros((T, size, size, 3), np.uint8); cen = np.zeros((T, 2), np.float32)
    for t in range(T):
        frames[t, :, :] = c_field
        cx, cy = x0 + vx * t, y0 + vy * t; cen[t] = [cx, cy]
        a, b = int(round(cx - box / 2)), int(round(cy - box / 2))
        frames[t, max(0, b):b + box, max(0, a):a + box] = c_box
    return frames, cen, dict(L_field=Lf, L_box=Lb)


def two_box_clip(T=12, size=84, box=8, L=80.0, hue_a=0.0, hue_b=0.55, sat=0.55):
    """TWO static boxes of equal luminance L, different hues, on a dark field — magno colour-blindness check:
    no luminance variation ⇒ no spurious motion; chroma differs ⇒ parvo separates them."""
    ca, La = color_at_luminance(hue_a, sat, L); cb, Lb = color_at_luminance(hue_b, sat, L)
    frames = np.zeros((T, size, size, 3), np.uint8)
    frames[:, 25:25 + box, 20:20 + box] = ca; frames[:, 50:50 + box, 55:55 + box] = cb
    return frames, dict(L_a=La, L_b=Lb)


# ---- soft-colour render for the real games (Stage-0 ablation; M1 feeds these) ----
GAME_HUES = {  # entity NAME → hue (perceptually distinct, soft); field/background handled separately
    "tank": 0.33, "opponent": 0.60, "shell": 0.13,                 # combat: green / blue / amber
    "ball": 0.13, "paddle": 0.33, "opp": 0.60,                     # pong/breakout: amber / green / blue
    "ship": 0.33, "alien": 0.78, "bullet": 0.13, "bomb": 0.0,      # space invaders: green / violet / amber / red
}
FIELD_HUE = 0.02; FIELD_SAT = 0.25; SOFT_SAT = 0.55


def render_soft(game, renderer_cls, h=84, w=84, hue_override=None):
    """render a game frame in SOFT COLOUR: each entity gets its hue at luminance = its grayscale `val`; the field
    keeps its luminance too. This is NOT a second renderer — it is just a COLOUR POLICY handed to the one shared
    Renderer, so geometry (boxes, sprites, the tank barrel) is defined exactly once and the proposer's soft input
    can never drift from the binder's grayscale input. Returns RGB uint8 (h,w,3).
    hue_override: optional dict {entity_index: hue} — recolour one entity at its SAME luminance (the V2
    recolour-intervention control: grayscale input is unchanged, only chroma moves — isoluminant by construction)."""
    hues = hue_override or {}

    def colorize(e, ei, shade):                      # entity sub-box → soft rgb at luminance = val·shade
        hue = hues.get(ei, GAME_HUES.get(e.name, 0.0))
        rgb, _ = color_at_luminance(hue, SOFT_SAT, float(e.val) * shade)
        return rgb

    def field_colorize(_row):
        rgb, _ = color_at_luminance(FIELD_HUE, FIELD_SAT, 120)
        return rgb

    r = renderer_cls(game, h, w, grayscale=False, colorize=colorize, field_colorize=field_colorize)
    return r.render()
