"""
Interactive player for the canonical simulator — play ANY game with the keyboard, or watch a random/heuristic
rollout. One entry point for every game in the GAMES registry (Pong, Breakout, Combat, Space Invaders, Pac-Man).

    python simulator/play.py <game> [--auto] [--fps N] [--seed S] [--scale PX]

Controls (interactive): arrow keys = move · space = FIRE · n = new episode (reseed) · q / esc = quit.
--auto plays a random policy (no keyboard needed — useful for a quick headless sanity check / screenshot).
"""
from __future__ import annotations
import os, sys, argparse
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))                        # repo root, so `import simulator` works
from simulator import GAMES, Renderer
from simulator.core import NOOP, FIRE, DOWN, UP, LEFT, RIGHT

# keyboard → action constant (a game ignores actions outside its own action set — harmless).
_KEYS = {"up": UP, "down": DOWN, "left": LEFT, "right": RIGHT, " ": FIRE, "space": FIRE}


def _step_and_render(g, renderer, action):
    """Advance the game one tick with `action`, returning (rgb_frame, info, done)."""
    info, _, done = g.step(int(action))
    return renderer.render(), info, done


def main():
    """Parse args, open the game, and run the interactive (matplotlib) loop or an --auto random rollout."""
    ap = argparse.ArgumentParser(description="Interactive player for the canonical simulator.")
    ap.add_argument("game", nargs="?", default="pong", choices=list(GAMES),
                    help="which game to play (default: pong)")
    ap.add_argument("--auto", action="store_true", help="random policy, no keyboard (headless-friendly)")
    ap.add_argument("--fps", type=int, default=15, help="frames per second")
    ap.add_argument("--seed", type=int, default=0, help="episode seed")
    ap.add_argument("--scale", type=int, default=420, help="window size in pixels")
    args = ap.parse_args()

    g = GAMES[args.game](); g.reset(args.seed)
    renderer = Renderer(g, args.scale, args.scale, grayscale=False)
    rng = np.random.default_rng(args.seed)

    import matplotlib
    if args.auto and not os.environ.get("DISPLAY") and sys.platform != "darwin":
        matplotlib.use("Agg")                                    # headless: still runs, saves a frame at the end
    import matplotlib.pyplot as plt
    from matplotlib import animation

    state = {"action": NOOP, "seed": args.seed}
    fig, ax = plt.subplots(figsize=(4, 4)); ax.axis("off"); fig.patch.set_facecolor("#0b0e14")
    im = ax.imshow(renderer.render()); ax.set_title(f"{args.game}", color="#ddd")

    def on_key(event):
        """Keyboard handler: latch the movement/fire action, reseed on 'n', quit on q/esc."""
        k = (event.key or "").lower()
        if k in ("q", "escape"):
            plt.close(fig); return
        if k == "n":
            state["seed"] += 1; g.reset(state["seed"]); state["action"] = NOOP; return
        state["action"] = _KEYS.get(k, NOOP)

    def on_release(event):
        """Release handler: stop moving when the key is let go (momentary control)."""
        state["action"] = NOOP

    if not args.auto:
        fig.canvas.mpl_connect("key_press_event", on_key)
        fig.canvas.mpl_connect("key_release_event", on_release)

    def update(_):
        """Timer tick: pick the action (held key, or random in --auto), step, render, auto-reseed on episode end."""
        action = int(rng.integers(6)) if args.auto else state["action"]
        frame, info, done = _step_and_render(g, renderer, action)
        im.set_data(frame)
        if done:
            state["seed"] += 1; g.reset(state["seed"])
        return (im,)

    ani = animation.FuncAnimation(fig, update, interval=1000 // max(args.fps, 1), blit=False, cache_frame_data=False)
    print(f"playing {args.game}  (controls: arrows=move, space=fire, n=new, q=quit)  {'[auto]' if args.auto else ''}", flush=True)
    plt.show()
    _ = ani                                                      # keep a reference so the animation isn't GC'd


if __name__ == "__main__":
    main()
