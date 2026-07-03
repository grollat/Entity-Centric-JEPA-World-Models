"""Quick look at the Space Invaders sim — a competent policy plays a winning game, rendered to MP4."""
from __future__ import annotations
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_P2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2")
_P0 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase0")
sys.path.insert(0, _P2); sys.path.insert(0, _P0)
from sim import GAMES, Renderer
from sim.core import NOOP, FIRE, LEFT, RIGHT
from softcolor import render_soft
import imageio.v2 as imageio
import imageio_ffmpeg
os.environ["IMAGEIO_FFMPEG_EXE"] = imageio_ffmpeg.get_ffmpeg_exe()
OUT = os.path.join(_P0, "..", "results", "space_invaders.mp4")
HW = (288, 240)                                                        # render h,w (1.2× of sim 240×200)


def _lane(x):
    bunkers = [(22 + s * 7, 22 + (s + 3) * 7) for s in (2, 10, 18)]
    return not any(a - 3 <= x <= b + 3 for a, b in bunkers)


def play(seed):
    g = GAMES["space_invaders"](); g.reset(seed); frames = []
    for t in range(2400):
        frames.append(render_soft(g, Renderer, h=HW[0], w=HW[1]))
        al = [e for e in g.info()["entities"] if e.name == "alien"]
        bombs = [e for e in g.info()["entities"] if e.name == "bomb"]
        danger = [b for b in bombs if abs(b.x - g.px) < 12 and b.y > 150]
        if danger:
            a = RIGHT if danger[0].x < g.px else LEFT
        elif al:
            tgt = sorted([e for e in al if _lane(e.x)], key=lambda e: -e.y); tx = tgt[0].x if tgt else min(a.x for a in al)
            a = LEFT if g.px > tx + 3 else RIGHT if g.px < tx - 3 else (FIRE if g.bullet is None else NOOP)
        else:
            a = NOOP
        g.step(int(a))
        if g.done:
            break
    return frames, g.alive.sum() == 0, g.score_me


def run():
    for seed in range(40):
        frames, won, sc = play(seed)
        if won and len(frames) > 200:
            print(f"win @seed {seed}: {len(frames)} frames, score {sc}", flush=True)
            os.makedirs(os.path.dirname(OUT), exist_ok=True)
            wr = imageio.get_writer(OUT, fps=24, codec="libx264", quality=8, macro_block_size=16)
            for fr in frames[::1]:
                wr.append_data(fr)
            wr.close()
            print(f"saved {os.path.abspath(OUT)}")
            return
    print("no win found in scan")


if __name__ == "__main__":
    run()
