"""
Play Pac-Man interactively (human keyboard). Run LOCALLY on your Mac in a normal terminal (needs a GUI window):

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase5/pac_play_interactive.py [seed]

Controls: arrow keys or WASD to steer · R to restart · Q/Esc to quit.
Pac-Man moves along corridors and turns at junctions when your buffered direction opens up (classic Pac-Man feel).
Eat pellets (+10), power-pellets (+50 → ghosts turn blue & edible, +200 each), fruit (+100); avoid ghosts (−1 life).
"""
from __future__ import annotations
import os, sys
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2"))
import matplotlib
for backend in ("MacOSX", "TkAgg", "QtAgg"):                       # pick an interactive backend
    try:
        matplotlib.use(backend); break
    except Exception:
        continue
import matplotlib.pyplot as plt
from matplotlib import animation
from sim import GAMES, Renderer
from sim.core import NOOP, UP, DOWN, LEFT, RIGHT

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
KEYMAP = {"up": UP, "w": UP, "down": DOWN, "s": DOWN, "left": LEFT, "a": LEFT, "right": RIGHT, "d": RIGHT}


def main():
    g = GAMES["pacman"](); g.reset(SEED); want = [LEFT]; over = [False]
    fig, ax = plt.subplots(figsize=(4.6, 4.6)); ax.axis("off"); fig.patch.set_facecolor("#000")
    fig.canvas.manager.set_window_title("Pac-Man — arrows/WASD · R restart · Q quit")
    im = ax.imshow(Renderer(g, 300, 300, grayscale=False).render())
    hud = ax.set_title("", color="#eee", fontsize=12, fontweight="bold")

    def on_key(e):
        k = (e.key or "").lower()
        if k in KEYMAP:
            want[0] = KEYMAP[k]
        elif k == "r":
            g.reset(SEED); want[0] = LEFT; over[0] = False
        elif k in ("q", "escape"):
            plt.close(fig)
    fig.canvas.mpl_connect("key_press_event", on_key)

    def upd(_):
        if not over[0]:
            _, _, done = g.step(int(want[0]))
            if done:
                over[0] = True
        im.set_data(Renderer(g, 300, 300, grayscale=False).render())
        won = (g.pellets.sum() + g.power.sum()) <= 0
        state = ("  YOU WIN!" if won else "  GAME OVER — press R") if over[0] else (" FRIGHT" if g.fright > 0 else "")
        hud.set_text(f"score {g.score}   lives {g.lives}{state}")
        hud.set_color("#7CFC8A" if (over[0] and won) else "#ff6b6b" if over[0] else "#eee")
        return im, hud

    anim = animation.FuncAnimation(fig, upd, interval=90, blit=False, cache_frame_data=False)
    plt.show()


if __name__ == "__main__":
    main()
