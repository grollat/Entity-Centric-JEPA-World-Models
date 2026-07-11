"""
Interactive player for the homemade-Atari games — play ANY game with the keyboard, or watch a random rollout.
One entry point for every game in the GAMES registry (Pong, Breakout, Combat, Space Invaders, Pac-Man).

    python play.py <game> [--auto] [--fps N] [--seed S] [--scale PX]

Controls (interactive): arrow keys = move · space = FIRE · n = new episode (reseed) · q / esc = quit.
--auto plays a random policy (no keyboard — a quick headless sanity check / screenshot).
"""
from __future__ import annotations
import os, sys, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))    # repo root so `core`/`games` import
from games import GAMES
from core.render import Renderer
from core.game import NOOP, FIRE, DOWN, UP, LEFT, RIGHT

_KEYS = {"up": UP, "down": DOWN, "left": LEFT, "right": RIGHT, " ": FIRE, "space": FIRE}


def main():
    ap = argparse.ArgumentParser(description="Interactive player for the homemade-Atari games.")
    ap.add_argument("game", nargs="?", default="pong", choices=list(GAMES))
    ap.add_argument("--auto", action="store_true", help="random policy, no keyboard (headless-friendly)")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scale", type=int, default=420, help="window size in pixels")
    args = ap.parse_args()

    g = GAMES[args.game](); g.reset(args.seed)
    renderer = Renderer(g, args.scale, args.scale, grayscale=False)
    rng = np.random.default_rng(args.seed)

    import matplotlib
    if args.auto and not os.environ.get("DISPLAY") and sys.platform != "darwin":
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation

    state = {"action": NOOP, "seed": args.seed}
    fig, ax = plt.subplots(figsize=(4, 4)); ax.axis("off"); fig.patch.set_facecolor("#0b0e14")
    im = ax.imshow(renderer.render()); ax.set_title(args.game, color="#ddd")

    def on_key(event):
        k = (event.key or "").lower()
        if k in ("q", "escape"):
            plt.close(fig); return
        if k == "n":
            state["seed"] += 1; g.reset(state["seed"]); state["action"] = NOOP; return
        state["action"] = _KEYS.get(k, NOOP)

    def on_release(event):
        state["action"] = NOOP

    if not args.auto:
        fig.canvas.mpl_connect("key_press_event", on_key)
        fig.canvas.mpl_connect("key_release_event", on_release)

    def update(_):
        action = int(rng.integers(6)) if args.auto else state["action"]
        info, _, done = g.step(int(action))
        im.set_data(renderer.render())
        if done:
            state["seed"] += 1; g.reset(state["seed"])
        return (im,)

    ani = animation.FuncAnimation(fig, update, interval=1000 // max(args.fps, 1), blit=False, cache_frame_data=False)
    print(f"playing {args.game}  (arrows=move, space=fire, n=new, q=quit)  {'[auto]' if args.auto else ''}", flush=True)
    plt.show()
    _ = ani


if __name__ == "__main__":
    main()
