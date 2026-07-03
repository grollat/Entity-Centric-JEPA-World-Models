"""
Visualize slot binding via the decoder masks (Phase-2 artifact).

The spatial-broadcast decoder emits a softmax-over-slots mask per pixel, so the
masks literally show which slot claimed which region. A successful binder should
show distinct slots for ball / paddle / brick-wall. Saves a grid:
  row 1: input frame, full reconstruction
  row 2..: each slot's mask (and its masked reconstruction)

  python -m jepa.viz_slots --ckpt jepa/entity_jepa_recon.pt \
      --records "data/records,data/records_rand" --out data/slot_masks.png
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.models import EntityJEPA          # noqa: E402
from jepa.train import get_device           # noqa: E402


@torch.no_grad()
def main(ckpt, records, out, n_examples=4, seed_pick=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dev = get_device()
    sd = torch.load(ckpt, map_location=dev)
    cfg = sd["config"]
    if not cfg.get("use_decoder"):
        raise SystemExit("checkpoint has no decoder; train with --recon first")
    model = EntityJEPA(num_slots=cfg["num_slots"], d_slot=cfg["d_slot"],
                       use_decoder=True).to(dev)
    model.load_state_dict(sd["model"])
    model.eval()

    from jepa.data import make_dataset
    ds = make_dataset(records, limit=10)
    K = cfg["num_slots"]

    # Pick frames where the ball is in play (some motion) for a clear picture.
    idxs = np.linspace(0, len(ds) - 1, n_examples).astype(int)
    fig, axes = plt.subplots(n_examples, K + 2, figsize=(1.5 * (K + 2), 1.6 * n_examples))
    if n_examples == 1:
        axes = axes[None, :]
    for r, i in enumerate(idxs):
        obs, action, nxt, ball, paddle = ds[i]
        x = obs[None].to(dev)
        slots = model.bind(x)
        recon, masks = model.decoder(slots)         # recon (1,4,84,84), masks (1,K,1,84,84)
        cur = obs[-1].numpy()                        # latest frame the model sees
        rec_last = recon[0, -1].cpu().numpy()        # reconstructed latest frame
        m = masks[0, :, 0].cpu().numpy()             # (K,84,84)

        axes[r, 0].imshow(cur, cmap="gray"); axes[r, 0].set_title("input" if r == 0 else "", fontsize=8)
        axes[r, 1].imshow(rec_last, cmap="gray"); axes[r, 1].set_title("recon" if r == 0 else "", fontsize=8)
        for k in range(K):
            axes[r, 2 + k].imshow(m[k], cmap="viridis", vmin=0, vmax=1)
            if r == 0:
                axes[r, 2 + k].set_title(f"slot {k}", fontsize=8)
        for c in range(K + 2):
            axes[r, c].axis("off")
    fig.suptitle("Slot decoder masks — which slot bound which entity (Phase 2)", fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="jepa/entity_jepa_recon.pt")
    p.add_argument("--records", default="data/records,data/records_rand")
    p.add_argument("--out", default="data/slot_masks.png")
    p.add_argument("--examples", type=int, default=4)
    args = p.parse_args()
    main(args.ckpt, args.records, args.out, n_examples=args.examples)
