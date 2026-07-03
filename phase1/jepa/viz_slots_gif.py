"""
"What the model sees" — a GIF of the slot encoding. Per frame: the game frame with the bound entity
slots overlaid (ball/paddle localized by DECODING their slot latents), the pixels-only seed keypoints
(where the binder reads), and the live 5×32 slot-embedding heatmap (the actual latent code z). Uses
the GEN1c pixels-only seed (TransporterSeed) — the current architecture.

  python -m jepa.viz_slots_gif --episode data/records/tracking-0.npz --n 110
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.train import get_device
from jepa.phaseb import BALL_SLOT, PADDLE_SLOT
from jepa.g2b_brickfield import _load_frozen, STACK
from jepa.data import load_records, _replay_single_frames
from jepa.transporter_seed import TransporterSeed
from jepa.gen1c_foldin import _seed_for

W, H, S, STRIDE = 200.0, 240.0, 84.0, 3
SLOT_NAMES = ["ball (0)", "paddle (1)", "static (2)", "static (3)", "static (4)"]
SLOT_COL = ["#6cb6ff", "#7ee787", "#8b97a7", "#8b97a7", "#8b97a7"]


@torch.no_grad()
def _fit_readouts(m, ts, dev, records):
    """slot -> position decoders (for drawing markers): ball-slot->(x,y), paddle-slot->x. Pixels-seeded."""
    Zb, Yb, Zp, Yp = [], [], [], []
    for rec in records:
        f, s = _replay_single_frames(rec); fr = f.astype(np.float32) / 255.0
        seed = _seed_for(ts, fr, np.array(rec.actions), "B")
        for t in range(STACK * STRIDE, len(s) - 1, STRIDE):
            if not s[t]["launched"] or t >= len(fr):
                continue
            idx = [max(0, t - (STACK - 1 - k) * STRIDE) for k in range(STACK)]
            obs = torch.from_numpy(fr[idx])[None].to(dev)
            z = m.bind_cond(obs, torch.from_numpy(seed[t])[None].to(dev))[0].cpu().numpy()
            Zb.append(z[BALL_SLOT]); Yb.append([s[t]["ball"]["x"], s[t]["ball"]["y"]])
            Zp.append(z[PADDLE_SLOT]); Yp.append(s[t]["paddle"]["x"])
            if len(Zb) >= 5000:
                break
        if len(Zb) >= 5000:
            break
    def fit(Z, Y):
        Z = np.clip(np.nan_to_num(np.array(Z)), -50, 50); mu, sd = Z.mean(0), Z.std(0); sd[sd < 1e-4] = 1
        R = Ridge(1.0).fit((Z - mu) / sd, np.array(Y))
        return lambda z: R.predict((np.clip(np.nan_to_num(z), -50, 50) - mu) / sd)
    return fit(Zb, Yb), fit(Zp, Yp)


@torch.no_grad()
def make_gif(episode, out="results/slot_encoding.gif", n=110):
    dev = get_device()
    m, cfg = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev)
    ts = TransporterSeed(dev)
    Rball, Rpad = _fit_readouts(m, ts, dev, load_records("data/records,data/records_rand", 16))
    rec = load_records(episode, 1)[0] if os.path.isdir(episode) else _one(episode)
    f, s = _replay_single_frames(rec); fr = f.astype(np.float32) / 255.0
    seed = _seed_for(ts, fr, np.array(rec.actions), "B")

    ticks = [t for t in range(STACK * STRIDE, len(s) - 1, STRIDE) if s[t]["launched"] and t < len(fr)][:n]
    Zs, frames, decb, decp, seeds = [], [], [], [], []
    for t in ticks:
        idx = [max(0, t - (STACK - 1 - k) * STRIDE) for k in range(STACK)]
        obs = torch.from_numpy(fr[idx])[None].to(dev)
        z = m.bind_cond(obs, torch.from_numpy(seed[t])[None].to(dev))[0].cpu().numpy()
        Zs.append(z); frames.append(f[t])
        decb.append(Rball(z[BALL_SLOT][None])[0]); decp.append(Rpad(z[PADDLE_SLOT][None])[0])
        seeds.append(seed[t])
    Zs = np.array(Zs)
    vmax = np.percentile(np.abs(np.nan_to_num(Zs)), 99)            # fixed diverging scale across frames

    imgs = []
    for i, t in enumerate(ticks):
        fig = plt.figure(figsize=(8.4, 3.4), dpi=110)
        fig.patch.set_facecolor("#0e1116")
        # --- left: frame + bound entities ---
        axf = fig.add_axes([0.02, 0.08, 0.42, 0.84]); axf.set_facecolor("#000")
        axf.imshow(frames[i], cmap="gray", vmin=0, vmax=255, interpolation="nearest", extent=[0, W, H, 0])
        bx, by = decb[i]; px = float(decp[i])
        # seed keypoints (where the binder reads) — hollow
        sbx = (seeds[i][0, 0] + 1) / 2 * W; sby = (seeds[i][0, 1] + 1) / 2 * H
        spx = (seeds[i][1, 0] + 1) / 2 * W
        axf.scatter([sbx], [sby], s=120, facecolors="none", edgecolors="#6cb6ff", linewidths=1.2, label="ball seed (read)")
        axf.scatter([spx], [220], s=120, facecolors="none", edgecolors="#7ee787", linewidths=1.2)
        # decoded slot positions (what the slot ENCODES) — filled
        axf.scatter([bx], [by], s=42, c="#6cb6ff", edgecolors="w", linewidths=0.5, label="ball slot → pos")
        axf.scatter([px], [220], s=42, c="#7ee787", edgecolors="w", linewidths=0.5, label="paddle slot → pos")
        axf.set_xlim(0, W); axf.set_ylim(H, 0); axf.set_xticks([]); axf.set_yticks([])
        axf.set_title("what the model sees  ·  bound entities", color="#e6edf3", fontsize=9)
        # --- right: slot embedding heatmap z (5 x 32) ---
        axh = fig.add_axes([0.52, 0.18, 0.45, 0.66])
        axh.imshow(np.nan_to_num(Zs[i]), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto", interpolation="nearest")
        axh.set_yticks(range(5)); axh.set_yticklabels(SLOT_NAMES, fontsize=8)
        for tick, c in zip(axh.get_yticklabels(), SLOT_COL):
            tick.set_color(c)
        axh.set_xticks([0, 15, 31]); axh.set_xticklabels(["0", "dim", "31"], fontsize=7, color="#8b97a7")
        axh.tick_params(colors="#8b97a7")
        axh.set_title("slot encoding  z ∈ (5 slots × 32)", color="#e6edf3", fontsize=9)
        fig.text(0.5, 0.02, f"frame {t}  ·  pixels-only seed (Transporter)  ·  hollow = where it reads, filled = what the slot decodes",
                 ha="center", color="#8b97a7", fontsize=7.5)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        imgs.append(buf); plt.close(fig)

    from PIL import Image
    ims = [Image.fromarray(a) for a in imgs]
    os.makedirs("results", exist_ok=True)
    ims[0].save(out, save_all=True, append_images=ims[1:], duration=80, loop=0)
    print(f"saved {out}  ({len(ims)} frames)")


def _one(path):
    from breakout_sim.record import EpisodeRecord
    return EpisodeRecord.load(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", default="data/records/tracking-0.npz")
    ap.add_argument("--n", type=int, default=110)
    ap.add_argument("--out", default="results/slot_encoding.gif")
    a = ap.parse_args()
    make_gif(a.episode, a.out, a.n)
