"""
Visualize the model PLAYING Space Invaders (optimistic closed-loop controller, a winning game) with:
  • world-model SLOT markers — ship / bomb / bullet / the foveated target aliens (the entities the model tracks),
  • the FOVEA — a bright spotlight on where the model is FOCUSING right now: the goal-foveated TARGET (the alien it
    is aiming a vertical shot at) and the foveated THREAT (the nearest incoming bomb it is dodging). The periphery
    is dimmed so the fovea stands out, with a magnified "foveal view" inset (the high-res parvo read).
Goal-directed attention: the fovea is driven by the OBJECTIVE (what to shoot / what to dodge), not bottom-up.

!!! NOT SHAREABLE YET (honesty caveat) !!!  This renders the learned-attention *selection* over **oracle**
entity positions (`g.info()`), with an **analytic** leading intercept (sim-config kinematics, NOT the world
model), and the fovea is chosen over the full oracle entity set so it can land on an alien that is NOT one of
the bound slots. So the perfect, jitter-free tracking is the oracle-state tell. This is a PRECHECK
visualization, not the "learned perception" demo. Regenerate for sharing/paper only after the perception-only
controller exists (`phase2/prompts/claude_code_fully_learned_controller.md`): fovea = highest-attention BOUND
PERCEIVED slot, drawn at its perceived (jittery) position, leading from the world model.

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/si_play_gif.py
→ results/space_invaders_play.gif  (+ .mp4)
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation, patches
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.linear_model import Ridge
from sim import GAMES, Renderer
from sim.core import FIRE, LEFT, RIGHT, NOOP
from foveal_precheck import shoot_target, dodge_target
import si_control as ctrl
import si_world as w
import si_world_eval as wev
import si_attention as A
import si_attn_bench as B

dev = wev.dev


def _load_model_and_readout(n=16, base=40000):
    """the SI world model + a linear slot-latent→position readout (so the slot marks are decoded FROM THE LATENT)."""
    m = wev._load(); Xs, Ys = [], []
    for ep in range(n):
        f, pos, pres, a = w.episode(base + ep)
        if len(f) < w.STACK + 2:
            continue
        Z = wev._bind_episode(m, f, pos, pres); px = wev._px(pos)
        for t in range(w.STACK, len(f)):
            for s in range(w.NS):
                if pres[t][s]:
                    Xs.append(Z[t][s]); Ys.append(px[t][s])
    R = Ridge(10.0).fit(np.array(Xs), np.array(Ys))
    print(f"world-model readout fit on {len(Xs)} slot-frames (R² {R.score(np.array(Xs), np.array(Ys)):.2f})", flush=True)
    return m, R


_SNAMES = ["ship", "bomb", "bullet", "alien", "alien", "alien", "alien"]

HH, WW = 336, 280                                   # display render (1.4× of sim 240×200)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "space_invaders_play")
ANAMES = {NOOP: "·", FIRE: "FIRE", LEFT: "←", RIGHT: "→"}


@torch.no_grad()
def capture(seed, m, R, ma):
    g = GAMES["space_invaders"](); g.reset(seed); data = []; grays = []
    for t in range(2400):
        rgb = Renderer(g, HH, WW, grayscale=False).render()
        grays.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0)
        al = [e for e in g.info()["entities"] if e.name == "alien"]
        tgt, thr = B.extract_fovea(ma, g)                          # learned-attention SELECTION over ORACLE positions (g.info) — scaffold
        # LEADING intercept — ANALYTIC kinematic formula from sim config (base_speed/speedup/dir), NOT the world model. SCAFFOLD.
        intercept = None
        if tgt is not None:
            flight = max(0.0, (g.cfg.ship_y - tgt[1]) / g.cfg.bullet_speed)
            depl = 1.0 - len(al) / (g.cfg.rows * g.cfg.cols)
            intercept = float(np.clip(tgt[0] + g.cfg.base_speed * (1 + g.cfg.speedup * depl) * g.dir * flight,
                                      g.cfg.ship_w / 2, g.cfg.width - g.cfg.ship_w / 2))
        # FOVEATED slots (the hybrid: a few attended entities, NOT all 24 — the formation is a FIELD), DECODED FROM
        # THE WORLD-MODEL LATENT: seed the binder at the foveated roles, bind over the frame stack, decode position
        # from the bound latent via the readout R. The marks are what the MODEL localizes, not the true positions.
        seed_pos, pres = w._slots(g); slots = []
        if len(grays) >= w.STACK:
            stk = np.stack([grays[max(0, len(grays) - 1 - (w.STACK - 1 - k) * w.STRIDE)] for k in range(w.STACK)])
            Z = m.bind_cond(torch.from_numpy(stk).float()[None].to(dev), torch.from_numpy(seed_pos[None]).float().to(dev),
                            present=torch.from_numpy(pres[None]).float().to(dev))[0].cpu().numpy()
            dec = R.predict(Z)                                      # (NS,2) decoded position in 84-px space
            for s in range(w.NS):
                if pres[s]:
                    slots.append((dec[s][0] / 84 * g.width, dec[s][1] / 84 * g.height, _SNAMES[s]))
        a = B.learned_action(ma, g)                               # the LEARNED-attention controller plays
        fb = None
        if al:                                                    # formation FIELD extent (the coarse gist)
            xs = [e.x for e in al]; ys = [e.y for e in al]
            fb = (min(xs) - 7, min(ys) - 6, max(xs) + 7, max(ys) + 6)
        data.append(dict(rgb=rgb, slots=slots, ship=(g.px, g.cfg.ship_y), tgt=tgt, thr=thr,
                         intercept=intercept, a=a, score=g.score_me, lives=g.lives, W=g.width, H=g.height, fb=fb))
        _, _, done = g.step(int(a))
        if done:
            break
    return data, g.alive.sum() == 0


def render_gif(seed=0):
    m, R = _load_model_and_readout(); ma = B._load()             # world model (slots) + learned-attention value (fovea)
    # the learned controller wins ~95%; take the first winning game
    for s in range(seed, seed + 20):
        data, won = capture(s, m, R, ma)
        if won and len(data) > 150:
            break
    data = data[::2]                                              # subsample for a lighter, 2× shareable clip
    print(f"seed {s}: {'WON' if won else 'lost'}, {len(data)} frames (subsampled)", flush=True)
    W, H = data[0]["W"], data[0]["H"]
    sx, sy = WW / W, HH / H

    fig, ax = plt.subplots(figsize=(5.2, 6.2), dpi=90); ax.set_xlim(0, WW); ax.set_ylim(HH, 0); ax.axis("off")
    fig.patch.set_facecolor("#0b0e14")
    im = ax.imshow(data[0]["rgb"], extent=[0, WW, HH, 0])
    field = patches.Rectangle((0, 0), 0, 0, facecolor="#7a5cff", alpha=0.12, ec="#7a5cff", lw=1.0); ax.add_patch(field)
    fovea = patches.Rectangle((0, 0), 0, 0, fill=False, ec="#39d0ff", lw=2.4); ax.add_patch(fovea)         # target fovea
    threat = patches.Rectangle((0, 0), 0, 0, fill=False, ec="#ff4d4d", lw=2.4, ls=(0, (3, 2))); ax.add_patch(threat)
    aimln, = ax.plot([], [], color="#39d0ff", lw=1.0, alpha=0.5)
    slot_sc = ax.scatter([], [], s=46, facecolors="none", edgecolors="#ffe08a", linewidths=1.3)            # slot marks
    title = ax.text(8, 18, "", color="#e8eef5", fontsize=11, fontweight="bold", family="monospace")
    flabel = ax.text(8, HH - 12, "", color="#39d0ff", fontsize=10, family="monospace")
    inset = fig.add_axes([0.70, 0.71, 0.26, 0.20]); inset.axis("off"); inset.set_title("fovea", color="#39d0ff", fontsize=8)
    iim = inset.imshow(data[0]["rgb"][:40, :40])

    def upd(i):
        d = data[i]; im.set_data(d["rgb"])
        sx_, sy_ = WW / d["W"], HH / d["H"]
        if d["fb"] is not None:                                   # formation field-gist box
            x0, y0, x1, y1 = d["fb"]; field.set_bounds(x0 * sx_, y0 * sy_, (x1 - x0) * sx_, (y1 - y0) * sy_)
            field.set_visible(True)
        else:
            field.set_visible(False)
        # world-model slot markers (entities the model tracks)
        pts = np.array([[x * sx_, y * sy_] for x, y, _ in d["slots"]]) if d["slots"] else np.empty((0, 2))
        slot_sc.set_offsets(pts)
        # FOVEA spotlight on the foveated target
        if d["tgt"] is not None:
            tx, ty = d["tgt"][0] * sx_, d["tgt"][1] * sy_; r = 22
            fovea.set_bounds(tx - r, ty - r, 2 * r, 2 * r); fovea.set_visible(True)
            # magnified foveal view (crop around the target, the high-res parvo read)
            cx, cy = int(d["tgt"][0] * sx_), int(d["tgt"][1] * sy_); c = 26
            crop = d["rgb"][max(0, cy - c):cy + c, max(0, cx - c):cx + c]
            if crop.size:
                iim.set_data(crop); iim.set_extent([0, crop.shape[1], crop.shape[0], 0])
                inset.set_xlim(0, crop.shape[1]); inset.set_ylim(crop.shape[0], 0)
            ax_x = d["ship"][0] * sx_; ix = (d["intercept"] or d["ship"][0]) * sx_
            aimln.set_data([ax_x, ix], [d["ship"][1] * sy_, ty])
        else:
            fovea.set_visible(False); aimln.set_data([], [])
        # FOVEA on the foveated threat (nearest incoming bomb)
        if d["thr"] is not None:
            hx, hy = d["thr"][0] * sx_, d["thr"][1] * sy_; r = 16
            threat.set_bounds(hx - r, hy - r, 2 * r, 2 * r); threat.set_visible(True)
        else:
            threat.set_visible(False)
        title.set_text(f"cleared {d['score']:2d}/24   lives {d['lives']}   act {ANAMES.get(d['a'],'?')}")
        foc = "target" + ("  +  threat" if d["thr"] is not None else "")
        flabel.set_text(f"PRECHECK: attention selection over ORACLE pos + analytic leading (not perception)")
        return im, field, fovea, threat, aimln, slot_sc, title, flabel, iim

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    anim = animation.FuncAnimation(fig, upd, frames=len(data), interval=45, blit=False)
    anim.save(OUT + ".gif", writer=animation.PillowWriter(fps=22)); print(f"saved {OUT}.gif", flush=True)
    try:
        import imageio_ffmpeg; matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
        anim.save(OUT + ".mp4", writer=animation.FFMpegWriter(fps=22, bitrate=2400)); print(f"saved {OUT}.mp4", flush=True)
    except Exception as e:
        print(f"(mp4 skipped: {e})", flush=True)
    plt.close(fig)


if __name__ == "__main__":
    render_gif()
