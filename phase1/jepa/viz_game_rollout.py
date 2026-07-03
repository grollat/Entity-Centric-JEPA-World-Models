"""
Play a full game with the deployed PIXELS-ONLY model and render an annotated GIF:
  • SLOT DETECTION   — where the model binds the ball / paddle (from the Transporter pixels-only seed)
  • ROLLOUT PREDICTION — the model's predicted ball trajectory (open-loop rollout of the slots)
  • predicted brick clears + the aim/crossing target
with an explicit legend strip.

  python -m jepa.viz_game_rollout
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.train import get_device
from jepa.phaseb import BALL_SLOT
from jepa.g2b_brickfield import _load_frozen, BL, BW, BTOP, BH, ROWS, COLS, STACK
from jepa.data import load_records
from jepa.g3b_aiming_full import CombinedAimer
from jepa.g3b_winsweep import WM, STRIDE
from jepa.transporter_seed import TransporterSeed
from jepa.gen1c_foldin import fit_ball_readout_pixels
from breakout_sim.core import BreakoutConfig, BreakoutCore, FIRE, NOOP
from breakout_sim.render import Renderer

W, H = 200.0, 240.0
DW, DH = 360, 300                     # display render size
SX, SY = DW / W, DH / H
LEG_H = 86                           # legend strip height
COL = dict(ball=(108, 182, 255), paddle=(126, 231, 135), traj=(0, 230, 230),
           brick=(240, 200, 70), aim=(214, 130, 255))


def _font(sz):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", sz)
    except Exception:
        return ImageFont.load_default()


def _dot(dr, x, y, r, fill=None, outline=None, wdt=1):
    dr.ellipse([x - r, y - r, x + r, y + r], fill=fill, outline=outline, width=wdt)


def _legend(dr, f):
    y0 = DH + 8
    items = [(COL["ball"], "ball slot (detected, pixels-only)"),
             (COL["paddle"], "paddle slot (detected)"),
             (COL["traj"], "predicted ball trajectory (rollout)"),
             (COL["brick"], "predicted brick clear"),
             (COL["aim"], "predicted crossing (aim target)")]
    for i, (c, txt) in enumerate(items):
        col = i % 2; row = i // 2
        x = 12 + col * 178; y = y0 + row * 24
        if txt.startswith("predicted ball traj"):
            _dot(dr, x + 5, y + 7, 3, fill=c)
        elif txt.startswith("predicted brick"):
            dr.rectangle([x, y + 3, x + 10, y + 11], outline=c, width=2)
        elif txt.startswith("predicted cross"):
            dr.line([x + 5, y, x + 5, y + 14], fill=c, width=2)
        else:
            _dot(dr, x + 5, y + 7, 5, outline=c, wdt=2)
        dr.text((x + 16, y), txt, fill=(210, 218, 228), font=f)


@torch.no_grad()
def play(seed=40123, max_ctrl=420, out="results/game_rollout.gif"):
    dev = get_device(); m, cfg = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev)
    C = CombinedAimer(dev, cfg); ts = TransporterSeed(dev)
    Rball = fit_ball_readout_pixels(m, ts, dev, STRIDE)
    wm = WM(C, m, dev, Rball, ts)
    gcfg = BreakoutConfig(lives=3, max_steps=99999, ball_speed=3.0)
    core = BreakoutCore(gcfg); core.reset(seed)
    rend84 = Renderer(core, 84, 84, grayscale=True); rgb = Renderer(core, DW, DH, grayscale=False)
    wm.reset(); f = _font(12); fb_ = _font(13)
    frames = []; cleared0 = int(core.bricks.sum())
    for cs in range(max_ctrl):
        wm.observe(core, rend84)
        a, cross, overlay = wm.act(core)
        # current slot detection (the pixels-only seed the binder used this tick)
        seed = None
        if wm.ident is not None and len(wm.fb) > STACK + 1:
            b, p, cal = wm.ident; now = len(wm.fb) - 1
            seed = wm.ts.step_seed(wm.fb[now - 1], wm.fb[now], b, p, cal)
        img = Image.new("RGB", (DW, DH + LEG_H), (14, 17, 22))
        img.paste(Image.fromarray(rgb.render()), (0, 0))
        dr = ImageDraw.Draw(img)
        if overlay is not None and len(overlay) == 2:
            traj, gone = overlay
            for (r, c) in gone:                                   # predicted brick clears
                x0 = (BL + c * BW) * SX; y0 = (BTOP + r * BH) * SY
                dr.rectangle([x0 + 1, y0 + 1, x0 + BW * SX - 1, y0 + BH * SY - 1], outline=COL["brick"], width=2)
            for (bx, by) in traj:                                 # rollout trajectory
                _dot(dr, bx * SX, by * SY, 2.5, fill=COL["traj"])
            if cross is not None:                                 # aim/crossing target
                dr.line([cross * SX, 215 * SY, cross * SX, 232 * SY], fill=COL["aim"], width=2)
        if seed is not None:                                      # SLOT DETECTION (draws the PIXELS-ONLY seed)
            bxs = (seed[0, 0] + 1) / 2 * W; bys = (seed[0, 1] + 1) / 2 * H; pxs = (seed[1, 0] + 1) / 2 * W
            _dot(dr, bxs * SX, bys * SY, 6, outline=COL["ball"], wdt=2)       # VIZ: bxs/bys = pixels-only seed, draw-only
            _dot(dr, pxs * SX, 220 * SY, 6, outline=COL["paddle"], wdt=2)     # VIZ: pxs = pixels-only seed; 220 = screen draw-y
        cleared = cleared0 - int(core.bricks.sum())
        dr.text((8, 6), f"PIXELS-ONLY model playing  ·  bricks cleared {cleared}  ·  lives {max(core.lives,0)}", fill=(235, 240, 245), font=fb_)
        _legend(dr, f)
        frames.append(np.array(img))
        dead = False
        for j in range(STRIDE):
            aa = a if (j < 3 or a == FIRE) else NOOP
            _i, _r, term, trunc = core.step(aa)
            if term or trunc:
                dead = True; break
        if dead:
            break
    ims = [Image.fromarray(x) for x in frames[::2]]
    os.makedirs("results", exist_ok=True)
    ims[0].save(out, save_all=True, append_images=ims[1:], duration=70, loop=0)
    print(f"saved {out}  ({len(ims)} frames, {len(frames)} ticks, {cleared0-int(core.bricks.sum())} bricks cleared)")


if __name__ == "__main__":
    play()
