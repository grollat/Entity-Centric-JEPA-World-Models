"""
Visualize "imprecise path, precise hit" on the CORRECTED dynamics-requiring task (leading a shot at the laterally-
moving formation). For each frame the ship could fire:
  • AUTOREGRESSIVE rollout — the world-model predictor rolled step-by-step, the target alien's position DECODED each
    step over the bullet's flight (the formation drifts laterally; the decoded path drifts off the TRUE path — the
    precision wall), vs
  • VALUE-EQUIVALENT head — a single direct readout "FIRE NOW → HIT / MISS  P(hit)" — the precise CONSEQUENCE, with
    no precise trajectory. Validated against the TRUE fire-outcome (sim roll).
The contrast: the AR formation path drifts, yet the head calls the hit right — trajectory precision is off the
critical path.

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/si_leadshot_viz.py
→ phase4/results/leadshot_value_equivalent.{gif,mp4}
"""
from __future__ import annotations
import os, sys, copy
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation, patches
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import GAMES, Renderer
from sim.core import NOOP, FIRE, LEFT, RIGHT
import si_world as w
import si_world_eval as wev
import si_cf_perceived as CF
import si_leadshot as L
import si_control as ctrl

dev = wev.dev
HH, WW = 336, 280; ROLLK = 8
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "leadshot_value_equivalent")


def trained_head():
    print("training leading-shot head…", flush=True)
    data = L.gen(34, 71000)
    Z = np.array([np.concatenate([d["zs"], d["za"]]) for d in data], np.float32); y = np.array([d["y"] for d in data])
    return L._train(L.MLP(64).to(dev), Z, y)


@torch.no_grad()
def capture(seed, m, R, head):
    g = GAMES["space_invaders"](); g.reset(seed); grays = []; rec = []; data = []
    for t in range(2400):
        rgb = Renderer(g, HH, WW, grayscale=False).render()
        grays.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0)
        al = [(e.x / g.width * 84, e.y / g.height * 84) for e in g.info()["entities"] if e.name == "alien"]
        rec.append(dict(rgb=rgb, aliens=al, ship=(g.px / g.width * 84, g.cfg.ship_y / g.height * 84)))
        if g.bullet is None and al and len(grays) > w.STACK:
            tx, ty = min(al, key=lambda p: abs(p[0] - rec[-1]["ship"][0]))
            sx, sy = rec[-1]["ship"]
            pos, pres = L._pos2((sx, sy), (tx, ty))
            z = CF._bind(m, CF._stack(grays, len(grays) - 1), pos, pres)
            ph = torch.sigmoid(head(torch.tensor(np.concatenate([z[0, 0].cpu().numpy(), z[0, 3].cpu().numpy()])[None]).to(dev)))[0].item()
            prm = torch.from_numpy(pres[None]).float().to(dev)
            p0, _ = L._pos2(rec[max(0, len(rec) - 1 - w.STRIDE)]["ship"], (tx, ty)); z0 = CF._bind(m, CF._stack(grays, len(grays) - 1 - w.STRIDE), p0, pres)
            win = [z0, z]; ar = []
            for _ in range(ROLLK):
                zhat = win[-1] + m.predictor(torch.stack(win, 1), torch.tensor([0]).to(dev), present=prm)[0]
                win = [win[1], zhat]; ar.append(R.predict(zhat[0].cpu().numpy())[3])    # decoded TARGET-alien position
            data.append(dict(fi=len(rec) - 1, tgt=(tx, ty), ship=(sx, sy), ph=ph,
                             true_hit=L.fire_hits(g), ar=np.array(ar)))
        g.step(int(ctrl.optimistic_action(g)))
        if g.done:
            break
    return rec, data


def render(seed=0):
    m = wev._load(); R = CF.fit_readout(m); head = trained_head(); head.eval(); torch.set_grad_enabled(False)
    for s in range(seed, seed + 20):
        rec, data = capture(s, m, R, head)
        if len(data) > 50:
            break
    print(f"seed {s}: {len(data)} fire-decisions", flush=True)
    sx_, sy_ = WW / 84, HH / 84

    fig, ax = plt.subplots(figsize=(5.0, 6.0), dpi=95); ax.set_xlim(0, WW); ax.set_ylim(HH, 0); ax.axis("off")
    fig.patch.set_facecolor("#0b0e14")
    im = ax.imshow(rec[data[0]["fi"]]["rgb"], extent=[0, WW, HH, 0])
    box = patches.Rectangle((0, 0), 0, 0, fill=False, ec="#39d0ff", lw=2.0); ax.add_patch(box)             # target alien
    bullet, = ax.plot([], [], color="#ffe08a", lw=1.4, alpha=0.8)                                          # bullet path (up)
    arl, = ax.plot([], [], color="#ff5d5d", lw=1.6, marker="o", ms=3, alpha=0.9)                           # AR alien drift
    truel, = ax.plot([], [], color="#9aa6b2", lw=1.0, ls=(0, (2, 2)), alpha=0.7)                           # true alien path
    hud = ax.text(8, 20, "", color="#e8eef5", fontsize=11, fontweight="bold", family="monospace")
    drift = ax.text(8, HH - 26, "", color="#ff8a8a", fontsize=8.5, family="monospace")
    leg = ax.text(8, HH - 12, "red = autoregressive formation drift   ·   HUD = value-equivalent FIRE→hit anchor",
                  color="#cdd6df", fontsize=7.5, family="monospace")

    def upd(i):
        d = data[i]; im.set_data(rec[d["fi"]]["rgb"]); tx, ty = d["tgt"]; sx, sy = d["ship"]
        box.set_bounds(tx * sx_ - 9, ty * sy_ - 9, 18, 18)
        bullet.set_data([sx * sx_, sx * sx_], [sy * sy_, 0])
        arl.set_data(np.r_[tx, d["ar"][:, 0]] * sx_, np.r_[ty, d["ar"][:, 1]] * sy_)
        # true target-alien path over the same window (nearest-match across frames)
        tp = [(tx, ty)]; cur = (tx, ty)
        for k in range(1, ROLLK + 1):
            fr = rec[min(d["fi"] + k * w.STRIDE, len(rec) - 1)]
            if fr["aliens"]:
                cur = min(fr["aliens"], key=lambda p: np.hypot(p[0] - cur[0], p[1] - cur[1]))
            tp.append(cur)
        tp = np.array(tp); truel.set_data(tp[:, 0] * sx_, tp[:, 1] * sy_)
        ar_err = float(np.hypot(d["ar"][-1, 0] - tp[-1, 0], d["ar"][-1, 1] - tp[-1, 1]))
        hit = d["ph"] > 0.5; ok = (int(hit) == d["true_hit"])
        hud.set_text(f"FIRE NOW → {'HIT ' if hit else 'MISS'}   P(hit)={d['ph']:.2f}   {'✓' if ok else '✗'} (true: {'hit' if d['true_hit'] else 'miss'})")
        hud.set_color("#7CFC8A" if hit else "#ff8a8a")
        drift.set_text(f"AR formation-path drift vs true: {ar_err:.0f}px")
        return im, box, bullet, arl, truel, hud, drift, leg

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    anim = animation.FuncAnimation(fig, upd, frames=len(data), interval=140, blit=False)
    anim.save(OUT + ".gif", writer=animation.PillowWriter(fps=7)); print(f"saved {OUT}.gif", flush=True)
    try:
        import imageio_ffmpeg; matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
        anim.save(OUT + ".mp4", writer=animation.FFMpegWriter(fps=7, bitrate=2200)); print(f"saved {OUT}.mp4", flush=True)
    except Exception as e:
        print(f"(mp4 skipped: {e})", flush=True)
    plt.close(fig)
    acc = np.mean([(d["ph"] > 0.5) == bool(d["true_hit"]) for d in data])
    print(f"head FIRE→hit call accuracy on this episode: {100*acc:.0f}%")


if __name__ == "__main__":
    render()
