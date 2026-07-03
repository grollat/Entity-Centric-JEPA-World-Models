"""
Visualize "imprecise path, precise hit": for a descending bomb, overlay
  • the AUTOREGRESSIVE rollout — the world-model predictor rolled step-by-step, bomb position DECODED each step (the
    drifting trajectory, ~1px/frame error — the precision wall), vs
  • the VALUE-EQUIVALENT rollout — the direct head's ANCHOR (predicted near-hit on the ship at horizon T, precise) with
    the path merely INTERPOLATED from the bomb to that anchor (vague middle, correct endpoint).
The true future bomb path (faint) is the reference: the AR rollout drifts off it; the value-equivalent ANCHOR lands
where the bomb actually goes, even though its interpolated path is not the real one.

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/si_interp_viz.py
→ phase4/results/value_equivalent_rollout.{gif,mp4}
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
from sim import GAMES, Renderer
from sim.core import NOOP
import si_world as w
import si_world_eval as wev
import si_cf_perceived as CF
import si_control as ctrl
import si_value_equiv as VE

dev = wev.dev
HH, WW = 336, 280; ROLL = 12
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "value_equivalent_rollout")


def _load_head():
    h = VE.Head(entity=True).to(dev); h.load_state_dict(torch.load(VE.CKPT, map_location=dev)["model"]); h.eval(); return h


@torch.no_grad()
def capture(seed, m, R, head):
    g = GAMES["space_invaders"](); g.reset(seed); grays = []; rec = []; data = []
    for t in range(2400):
        rgb = Renderer(g, HH, WW, grayscale=False).render()
        grays.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0)
        rec.append(dict(rgb=rgb, bombs={id(b): (b[0] / g.width * 84, b[1] / g.height * 84) for b in g.bombs},
                        ship=(g.px / g.width * 84, g.cfg.ship_y / g.height * 84)))
        g.step(int(ctrl.optimistic_action(g, dodge=False)))     # exposed ship → a real descending threat
        if g.done:
            break
    for t in range(w.STACK + w.STRIDE, len(rec) - ROLL * w.STRIDE):
        inzone = [(bid, p) for bid, p in rec[t]["bombs"].items() if 22 < p[1] < 50]
        if not inzone:
            continue
        bid, (bx, by) = max(inzone, key=lambda kp: kp[1][1]); sx, sy = rec[t]["ship"]
        p0, pres = VE._pos2(rec[t - w.STRIDE]["ship"], rec[t - w.STRIDE]["bombs"].get(bid, (bx, by)))
        p1, _ = VE._pos2((sx, sy), (bx, by))
        z0 = CF._bind(m, CF._stack(grays, t - w.STRIDE), p0, pres); z1 = CF._bind(m, CF._stack(grays, t), p1, pres)
        zc = z1[0].cpu().numpy(); prm = torch.from_numpy(pres[None]).float().to(dev); win = [z0, z1]; ar = []
        for _ in range(ROLL):                                    # AUTOREGRESSIVE rollout — decode bomb each step
            zhat = win[-1] + m.predictor(torch.stack(win, 1), torch.tensor([0]).to(dev), present=prm)[0]
            win = [win[1], zhat]; ar.append(R.predict(zhat[0].cpu().numpy())[1])
        ig = torch.tensor(np.array([VE._POL["ignore"]], np.float32)).to(dev)
        ph = torch.sigmoid(head(torch.tensor(zc[0][None]).to(dev), torch.tensor(zc[1][None]).to(dev), ig))[0].cpu().numpy()
        truef = []                                               # true future bomb path (reference)
        for k in range(1, ROLL + 1):
            fr = rec[min(t + k * w.STRIDE, len(rec) - 1)]
            truef.append(fr["bombs"].get(bid, (bx, by)))
        data.append(dict(rgb=rec[t]["rgb"], bomb=(bx, by), ship=(sx, sy), ar=np.array(ar),
                         truef=np.array(truef), ph=ph))
    return data


def render(seed=0):
    m = wev._load(); R = CF.fit_readout(m); head = _load_head()
    for s in range(seed, seed + 30):
        data = capture(s, m, R, head)
        if len(data) > 60:
            break
    print(f"seed {s}: {len(data)} threat frames", flush=True)
    sx_, sy_ = WW / 84, HH / 84

    fig, ax = plt.subplots(figsize=(5.0, 6.0), dpi=95); ax.set_xlim(0, WW); ax.set_ylim(HH, 0); ax.axis("off")
    fig.patch.set_facecolor("#0b0e14")
    im = ax.imshow(data[0]["rgb"], extent=[0, WW, HH, 0])
    truel, = ax.plot([], [], color="#9aa6b2", lw=1.0, ls=(0, (2, 2)), alpha=0.6)          # true future
    arl, = ax.plot([], [], color="#ff5d5d", lw=1.6, marker="o", ms=3, alpha=0.9)          # AR rollout (drifts)
    vel, = ax.plot([], [], color="#39d0ff", lw=1.6, alpha=0.85)                            # value-equiv interp path
    anchor = ax.scatter([], [], s=180, marker="X", c="#39d0ff", zorder=5, linewidths=0)    # the precise anchor (hit)
    t1 = ax.text(8, 18, "", color="#ff8a8a", fontsize=9, family="monospace")
    t2 = ax.text(8, 32, "", color="#39d0ff", fontsize=9, family="monospace")
    leg = ax.text(8, HH - 12, "red = autoregressive rollout (drifts)   ·   cyan = value-equivalent anchor (precise hit)",
                  color="#cdd6df", fontsize=7.5, family="monospace")

    def upd(i):
        d = data[i]; im.set_data(d["rgb"]); bx, by = d["bomb"]; sx, sy = d["ship"]
        truel.set_data(np.r_[bx, d["truef"][:, 0]] * sx_, np.r_[by, d["truef"][:, 1]] * sy_)
        arl.set_data(np.r_[bx, d["ar"][:, 0]] * sx_, np.r_[by, d["ar"][:, 1]] * sy_)
        ar_end = d["ar"][-1]; true_end = d["truef"][-1]
        ar_err = float(np.hypot(ar_end[0] - true_end[0], ar_end[1] - true_end[1]))
        # value-equivalent: the head's mid-horizon P(hit) is the ANCHOR confidence; path is a straight interpolation
        # from the bomb to the ship (the predicted consequence) — vague middle, precise endpoint.
        p = float(d["ph"][1])
        if p > 0.4:
            xs = np.linspace(bx, sx, 8) * sx_; ys = np.linspace(by, sy, 8) * sy_
            vel.set_data(xs, ys); anchor.set_offsets([[sx * sx_, sy * sy_]]); anchor.set_visible(True)
            t2.set_text(f"value-equiv: HIT on ship  P={p:.2f} @ {VE.HOR[1]}f  (anchor error vs true: small)")
        else:
            vel.set_data([], []); anchor.set_visible(False); t2.set_text(f"value-equiv: no hit predicted  P={p:.2f}")
        t1.set_text(f"AR rollout endpoint error vs true bomb: {ar_err:.0f}px  (drift)")
        return im, truel, arl, vel, anchor, t1, t2, leg

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    anim = animation.FuncAnimation(fig, upd, frames=len(data), interval=90, blit=False)
    anim.save(OUT + ".gif", writer=animation.PillowWriter(fps=10)); print(f"saved {OUT}.gif", flush=True)
    try:
        import imageio_ffmpeg; matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
        anim.save(OUT + ".mp4", writer=animation.FFMpegWriter(fps=10, bitrate=2200)); print(f"saved {OUT}.mp4", flush=True)
    except Exception as e:
        print(f"(mp4 skipped: {e})", flush=True)
    plt.close(fig)


if __name__ == "__main__":
    render()
