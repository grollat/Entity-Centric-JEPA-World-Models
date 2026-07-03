"""
Visualize the GATE-7 multi-channel, perception-only SI player — the game PLUS a live readout of the two LEARNED
value channels driving it. Top: the model playing (perception-only policy). Bottom: rolling traces of the emergent
PROGRESS channel value (green — expected near-term score; ticks up as it clears aliens) and the THREAT channel
"danger" = −V_threat (red — expected near-term life-loss; spikes as a bomb approaches, and the ship dodges).
The HUD shows the action and the arbitration mode (FIRE-while-moving vs DODGE when the threat channel dominates).

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/si_mc_gif.py
→ phase4/results/si_multichannel_play.{gif,mp4}
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation, gridspec
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase0"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import GAMES, Renderer
from sim.core import NOOP, FIRE, LEFT, RIGHT
import si_perceived_value as PV
import si_policy as SP
import si_multichannel as MC
import si_world as w
import si_world_eval as wev
import si_cf_perceived as CF

dev = SP.dev
HH, WW = 300, 300
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "si_multichannel_play")
ANAME = {NOOP: "NOOP", FIRE: "FIRE", LEFT: "LEFT", RIGHT: "RIGHT"}


def _load():
    vd = torch.load(MC.MC_VAL, map_location=dev, weights_only=False); m = MC.MultiChannel().to(dev); m.load_state_dict(vd["model"]); m.eval()
    pd = torch.load(MC.MC_POL, map_location=dev, weights_only=False); pol = SP.PolicyW().to(dev); pol.load_state_dict(pd["model"]); pol.eval()
    mu = vd["mu"]; return m, pol, np.where(mu > 0)[0], np.where(mu < 0)[0]


def _foveae84(feats, mask):
    """ship / threat / target as perceived kp ([-1,1]): ship=lowest; threat=lowest descender (vy>0);
    target=nearest-column upper non-descender."""
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return None, None, None
    kp = feats[:, :2]; vel = feats[:, 2:4]; ship = idx[int(np.argmax(kp[idx, 1]))]
    rest = [i for i in idx if i != ship]
    desc = [i for i in rest if vel[i, 1] > 0]; up = [i for i in rest if kp[i, 1] < kp[ship, 1] - 0.1 and vel[i, 1] <= 0]
    thr = max(desc, key=lambda i: kp[i, 1]) if desc else None
    tgt = min(up, key=lambda i: abs(kp[i, 0] - kp[ship, 0])) if up else None
    return kp[ship], (kp[thr] if thr is not None else None), (kp[tgt] if tgt is not None else None)


@torch.no_grad()
def capture(seed, m, pol, prog, thr, prop, wm=None, R=None):
    g = GAMES["space_invaders"](); g.reset(seed); prev = None; rec = []; grays = []
    for t in range(2400):
        rgb = Renderer(g, HH, WW, grayscale=False).render()
        grays.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0)
        feats, mask, gist, prev = PV.perceive(g, prop, prev); st, _ = SP.policy_state_wide(feats, mask, gist)
        _, V = m(torch.from_numpy(st[None]).to(dev)); V = V[0].cpu().numpy()
        a = SP.ACTIONS[int(torch.argmax(pol(torch.from_numpy(st[None]).to(dev))[0]).item())]
        vprog = float(V[prog].sum()); danger = float(-V[thr].sum()); dodging = danger > 0.4 and a in (LEFT, RIGHT)
        # world-model LATENT-decoded slot positions + the fovea
        skp, hkp, tkp = _foveae84(feats, mask); dec = []; fovea = None
        if wm is not None and len(grays) > w.STACK and skp is not None:
            pos = np.zeros((w.NS, 2), np.float32); pres = np.zeros(w.NS, np.float32); pos[0] = skp; pres[0] = 1.0
            if tkp is not None:
                pos[3] = tkp; pres[3] = 1.0
            if hkp is not None:
                pos[1] = hkp; pres[1] = 1.0
            try:
                z = CF._bind(wm, CF._stack(grays, len(grays) - 1), pos, pres); p = R.predict(z[0].cpu().numpy())
                dec = [(p[s, 0] / 84 * WW, p[s, 1] / 84 * HH) for s in (0, 1, 3) if pres[s] > 0]
            except Exception:
                dec = []
            fk = hkp if (dodging and hkp is not None) else tkp
            if fk is not None:
                fovea = (((fk[0] + 1) / 2 * WW, (fk[1] + 1) / 2 * HH), "threat" if (dodging and hkp is not None) else "target")
        rec.append(dict(rgb=rgb, a=a, vprog=vprog, danger=danger, dodging=dodging, dec=dec, fovea=fovea))
        _, _, done = g.step(int(a))
        if done:
            rec.append(dict(rgb=Renderer(g, HH, WW, grayscale=False).render(), a=NOOP, vprog=vprog, danger=danger,
                            dodging=False, dec=[], fovea=None, end=("WON" if g.alive.sum() == 0 else "DIED")))
            break
    return rec


def render():
    m, pol, prog, thr = _load(); prop = PV._proposer()
    wm = wev._load(); R = CF.fit_readout(wm); print("world-model readout fit (slot decode)", flush=True)
    best = None
    for s in range(60):                                            # pick a watchable episode: long, clears + at least one dodge
        rec = capture(200 + s, m, pol, prog, thr, prop, wm, R)
        dodges = sum(r["dodging"] for r in rec)
        if len(rec) > 120 and dodges > 3:
            best = rec; seed = 200 + s; break
        best = best or rec; seed = 200 + s
    end = best[-1].get("end", "?"); full = len(best)
    # trim to a watchable window centred on the dodge activity (keep the final outcome frame)
    dodmask = np.where([r["dodging"] for r in best])[0]
    if len(dodmask):
        c = int(np.median(dodmask)); lo = max(0, c - 130); hi = min(full, c + 190)
        best = best[lo:hi] + [best[-1]]
    print(f"seed {seed}: full {full} frames, {int(len(dodmask))} dodge-frames, outcome={end}; clip {len(best)} frames", flush=True)

    vp = np.array([r["vprog"] for r in best]); dg = np.array([r["danger"] for r in best]); T = len(best)
    fig = plt.figure(figsize=(4.8, 6.6), dpi=95); fig.patch.set_facecolor("#0b0e14")
    gs = gridspec.GridSpec(2, 1, height_ratios=[3.0, 1.15], hspace=0.12)
    axg = fig.add_subplot(gs[0]); axg.set_xlim(0, WW); axg.set_ylim(HH, 0); axg.axis("off")
    im = axg.imshow(best[0]["rgb"], extent=[0, WW, HH, 0])
    decsc = axg.scatter([], [], facecolors="none", edgecolors="#ffe08a", s=95, lw=1.6)   # slots DECODED from the WM latent
    fov = plt.Circle((-9, -9), 20, fill=False, ec="#39d0ff", lw=2.6); axg.add_patch(fov)  # fovea ring
    hud = axg.text(8, 20, "", color="#e8eef5", fontsize=12, fontweight="bold", family="monospace")
    leg2 = axg.text(6, HH - 8, "yellow ○ = slot decoded from latent    ○ = fovea (cyan target / red threat)",
                    color="#cdd6df", fontsize=6.6, family="monospace")
    border = axg.add_patch(plt.Rectangle((1, 1), WW - 2, HH - 2, fill=False, ec="#0b0e14", lw=4))

    axv = fig.add_subplot(gs[1]); axv.set_facecolor("#11151c")
    axv.set_ylim(min(-0.2, dg.min(), vp.min()) - 0.1, max(vp.max(), dg.max()) + 0.3)
    lp, = axv.plot([], [], color="#7CFC8A", lw=1.8, label="PROGRESS value (score-to-come)")
    ld, = axv.plot([], [], color="#ff5d5d", lw=1.8, label="THREAT danger (−V_threat)")
    cur = axv.axvline(0, color="#8a93a3", lw=0.8, ls=(0, (2, 2)))
    axv.legend(loc="upper left", fontsize=6.5, facecolor="#11151c", edgecolor="none", labelcolor="#cdd6df")
    axv.tick_params(colors="#8a93a3", labelsize=6); axv.set_xlabel("frame", color="#8a93a3", fontsize=7)
    for sp in axv.spines.values():
        sp.set_color("#2a2f38")

    W = 90                                                          # rolling window

    def upd(i):
        d = best[i]; im.set_data(d["rgb"])
        mode = "DODGE" if d["dodging"] else ("FIRE" if d["a"] == FIRE else ANAME[d["a"]])
        hud.set_text(f"{mode:5s}  progress={d['vprog']:+.2f}  danger={d['danger']:+.2f}")
        hud.set_color("#ff8a8a" if d["dodging"] else ("#7CFC8A" if d["a"] == FIRE else "#e8eef5"))
        border.set_edgecolor("#ff5d5d" if d["dodging"] else "#0b0e14")
        decsc.set_offsets(np.array(d["dec"]) if d.get("dec") else np.empty((0, 2)))    # latent-decoded slot marks
        if d.get("fovea"):
            (fx, fy), kind = d["fovea"]; fov.center = (fx, fy); fov.set_radius(20)
            fov.set_edgecolor("#ff5d5d" if kind == "threat" else "#39d0ff")
        else:
            fov.set_radius(0)
        lo = max(0, i - W); xs = np.arange(lo, i + 1)
        lp.set_data(xs, vp[lo:i + 1]); ld.set_data(xs, dg[lo:i + 1]); cur.set_xdata([i, i])
        axv.set_xlim(lo, max(i, W))
        if d.get("end"):
            hud.set_text(d["end"]); hud.set_color("#7CFC8A" if d["end"] == "WON" else "#ff5d5d")
        return im, hud, border, lp, ld, cur, decsc, fov, leg2

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    anim = animation.FuncAnimation(fig, upd, frames=T, interval=110, blit=False)
    anim.save(OUT + ".gif", writer=animation.PillowWriter(fps=9)); print(f"saved {OUT}.gif", flush=True)
    try:
        import imageio_ffmpeg; matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
        anim.save(OUT + ".mp4", writer=animation.FFMpegWriter(fps=9, bitrate=2400)); print(f"saved {OUT}.mp4", flush=True)
    except Exception as e:
        print(f"(mp4 skipped: {e})", flush=True)
    plt.close(fig)


if __name__ == "__main__":
    render()
