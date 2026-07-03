"""
Tiny visualization helpers — render a filmstrip of an episode to a PNG so the
data shape and physics can be eyeballed. Uses matplotlib only (no pygame).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .core import BreakoutConfig
from .env import BreakoutEnv
from .policies import make_policy


def filmstrip(out_path: str = "data/sample_strip.png",
              policy_name: str = "tracking", seed: int = 0,
              n_frames: int = 12, stride: int = 6,
              config: Optional[BreakoutConfig] = None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = config or BreakoutConfig()
    # Big RGB frames for the human strip; also grab the 84x84 gray the model sees.
    env = BreakoutEnv(cfg, obs_size=84, frame_stack=4, grayscale=True)
    policy = make_policy(policy_name, seed=seed)
    obs, info = env.reset(seed=seed)

    big, small = [], []
    t = 0
    while len(big) < n_frames:
        a = int(policy(obs, info))
        obs, r, term, trunc, info = env.step(a)
        if t % stride == 0:
            big.append(env.render())          # (H,W,3) large RGB
            small.append(obs[-1])             # latest 84x84 gray channel
        t += 1
        if term or trunc:
            break

    n = len(big)
    fig, axes = plt.subplots(2, n, figsize=(1.6 * n, 3.6))
    if n == 1:
        axes = axes[:, None]
    for i in range(n):
        axes[0, i].imshow(big[i]); axes[0, i].axis("off")
        axes[0, i].set_title(f"t={i*stride}", fontsize=7)
        axes[1, i].imshow(small[i], cmap="gray", vmin=0, vmax=255)
        axes[1, i].axis("off")
    axes[0, 0].set_ylabel("human RGB", fontsize=8)
    axes[1, 0].set_ylabel("model 84x84", fontsize=8)
    fig.suptitle(f"Breakout sim — policy={policy_name} seed={seed}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    print(f"saved {out_path}  ({n} frames, top=human RGB, bottom=model 84x84 gray)")


if __name__ == "__main__":
    filmstrip()
