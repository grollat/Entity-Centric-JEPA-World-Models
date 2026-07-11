"""
Visualize the build-4 pose-aware pipeline: a Combat episode + the ORIENTATION signal the architecture reads
(foveated, motion-masked moment tensor o=[m20−m02,2m11] → axis θ̂ and confidence |o|) for BOTH tanks + the
ACTION stream, over time. Each tank's estimated axis is overlaid on it (player=cyan, opponent=orange) next to
its true heading; a patch inset per tank shows the actual pixels the moment tensor reads. o is read at the true
position (localization is a solved, separate stage). Saves results/combat_pose*.gif.

    python -m portability.combat_pose_gif
"""
from __future__ import annotations
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PIL import Image
from sim import CombatCore, Renderer, LEFT, RIGHT, UP, DOWN, FIRE, NOOP
import portability.combat_episodes as ce
from portability.combat_orientation_state import RES, TANK
from portability.combat_foveation_sweep import _mask_bbox

W, H = 200.0, 240.0
DW, DH = 320, 384                       # display render (RGB)
PSZ = 48
ACT_NAME = {NOOP: "NOOP", FIRE: "FIRE", UP: "UP", DOWN: "DOWN", LEFT: "LEFT", RIGHT: "RIGHT"}
ACT_COL = {NOOP: "#888", FIRE: "#e4c441", UP: "#4caf50", DOWN: "#2e7d32", LEFT: "#42a5f5", RIGHT: "#1565c0"}
# per-tank colours: player (green tank) / opponent (blue tank)
EST = {0: "cyan", 1: "#ff9800"}; TRUE = {0: "red", 1: "white"}; NAME = {0: "player", 1: "opponent"}


def _wrap180(deg):
    return (deg + 90) % 180 - 90


def pose_read(f2, pos_sim, sW=RES, sH=RES, psz=PSZ):
    """the build-4 read at each position: motion-mask bbox → moment tensor o=[m20−m02,2m11]/(m20+m02), and the
    foveated patch (current-frame intensity in that bbox) the moments are computed on. Returns (o (T,2), patches)."""
    R = 1.6 * TANK / W * sW; T = len(f2); o = np.zeros((T, 2)); patches = np.zeros((T, psz, psz), np.uint8)
    for t in range(1, T):
        cx, cy = pos_sim[t, 0] / W * sW, pos_sim[t, 1] / H * sH
        bb = _mask_bbox(f2, t, cx, cy, R)
        if bb is None:
            continue
        ccx, ccy, Rb = bb; Hh, Ww = f2[t].shape
        x0, x1 = max(0, int(ccx - Rb)), min(Ww, int(ccx + Rb) + 1)
        y0, y1 = max(0, int(ccy - Rb)), min(Hh, int(ccy + Rb) + 1)
        sub = f2[t][y0:y1, x0:x1].astype(np.float64)
        if sub.size:
            patches[t] = np.array(Image.fromarray(sub.astype(np.uint8)).resize((psz, psz), Image.NEAREST))
        if sub.sum() > 1e-6 and sub.shape[0] >= 3 and sub.shape[1] >= 3:
            ys, xs = np.mgrid[y0:y1, x0:x1]; w = sub / sub.sum()
            mx = (w * xs).sum(); my = (w * ys).sum()
            m20 = (w * (xs - mx) ** 2).sum(); m02 = (w * (ys - my) ** 2).sum(); m11 = (w * (xs - mx) * (ys - my)).sum()
            tr = m20 + m02 + 1e-6; o[t] = [(m20 - m02) / tr, 2 * m11 / tr]
    return o, patches


def build(seed=7, decorrelate=False, max_steps=150):
    f84, tanks, head, acts, shells = ce.episode(seed, decorrelate=decorrelate, max_steps=max_steps)
    g = CombatCore(ce.CombatConfig(opp_independent=True) if decorrelate else None); g.reset(seed)
    rg = Renderer(g, RES, RES, grayscale=True); rr = Renderer(g, DH, DW, grayscale=False)
    gray, disp = [], []
    for a in acts:
        gray.append(rg.render().copy()); disp.append(rr.render().copy()); g.step(int(a))
    gray = np.array(gray); disp = np.array(disp, np.uint8); T = len(disp)
    th = np.zeros((T, 2)); cf = np.zeros((T, 2)); patches = np.zeros((2, T, PSZ, PSZ), np.uint8)
    for e in range(2):                                            # BOTH tanks: player(0), opponent(1)
        o, p = pose_read(gray, tanks[:, e].astype(np.float64))
        th[:, e] = 0.5 * np.arctan2(o[:, 1], o[:, 0]); cf[:, e] = np.linalg.norm(o, axis=1); patches[e] = p
    return disp, tanks, head, np.asarray(acts, int), th, cf, patches


def animate(seed=7, decorrelate=False, out_name="combat_pose.gif", fps=12):
    disp, tanks, head, acts, theta, conf, patches = build(seed, decorrelate)
    T = len(disp); t_axis = np.arange(T); cmax = max(conf.max(), 1e-3); sx, sy = DW / W, DH / H

    fig = plt.figure(figsize=(10.5, 6.6)); gs = fig.add_gridspec(3, 2, width_ratios=[1.0, 1.3], hspace=0.5, wspace=0.26)
    axg = fig.add_subplot(gs[:, 0]); axop = fig.add_subplot(gs[0, 1]); axoe = fig.add_subplot(gs[1, 1]); axa = fig.add_subplot(gs[2, 1])
    fig.suptitle(f"Combat build-4 pose-aware: orientation read (both tanks) + action  "
                 f"({'decorrelated enemy' if decorrelate else 'vs tracking enemy'})", fontsize=11, y=0.985)
    im = axg.imshow(disp[0]); axg.set_xticks([]); axg.set_yticks([])
    cap = axg.text(4, 14, "", color="w", fontsize=8, family="monospace")
    estln = {}; arr = {}; imp = {}; pln = {}
    for e in range(2):
        (estln[e],) = axg.plot([], [], "-", color=EST[e], lw=2.5)
        arr[e] = axg.annotate("", xytext=(0, 0), xy=(0, 0), arrowprops=dict(arrowstyle="-|>", color=TRUE[e], lw=2.0))
        axp = axg.inset_axes([0.66 if e == 0 else 0.02, 0.66, 0.32, 0.32]); axp.set_xticks([]); axp.set_yticks([])
        axp.set_title(f"{NAME[e]} patch", fontsize=6, color=EST[e], pad=1)
        for sp in axp.spines.values():
            sp.set_color(EST[e]); sp.set_linewidth(1.5)
        imp[e] = axp.imshow(patches[e][0], cmap="gray", vmin=0, vmax=255)
        (pln[e],) = axp.plot([], [], "-", color=EST[e], lw=2.0)

    cur = []
    for ax, e in [(axop, 0), (axoe, 1)]:
        ax.scatter(t_axis, _wrap180(np.degrees(head[:, e])), s=7, c=TRUE[e] if e == 0 else "#b8860b", label="true (mod180°)")
        ax.scatter(t_axis, np.degrees(theta[:, e]), s=7, c=EST[e], edgecolors="k", linewidths=0.2, label="est θ̂")
        cur.append(ax.axvline(0, color="k", lw=1)); ax.set_ylim(-95, 95); ax.set_xlim(0, T)
        ax.set_ylabel("θ (°)", fontsize=8); ax.set_title(f"{NAME[e]} orientation", fontsize=9); ax.legend(fontsize=6, loc="upper right", ncol=2)
    for t in range(T):
        axa.scatter(t, acts[t], s=20, c=ACT_COL.get(int(acts[t]), "#888"))
    cur.append(axa.axvline(0, color="k", lw=1))
    axa.set_yticks(sorted(ACT_NAME)); axa.set_yticklabels([ACT_NAME[k] for k in sorted(ACT_NAME)], fontsize=7)
    axa.set_xlim(0, T); axa.set_xlabel("frame"); axa.set_title("player action stream", fontsize=9)

    def upd(t):
        im.set_data(disp[t]); arts = [im, cap]
        for e in range(2):
            px, py = tanks[t, e, 0] * sx, tanks[t, e, 1] * sy; L = TANK * sx * 1.6
            ceo, seo = np.cos(theta[t, e]), np.sin(theta[t, e]); al = 0.2 + 0.8 * min(1.0, conf[t, e] / cmax)
            estln[e].set_data([px - ceo * L, px + ceo * L], [py - seo * L, py + seo * L]); estln[e].set_alpha(al)
            ch, sh = np.cos(head[t, e]), np.sin(head[t, e]); arr[e].set_position((px, py)); arr[e].xy = (px + ch * L, py + sh * L)
            imp[e].set_data(patches[e][t]); c = PSZ / 2; pl = PSZ * 0.42
            pln[e].set_data([c - ceo * pl, c + ceo * pl], [c - seo * pl, c + seo * pl]); pln[e].set_alpha(al)
            arts += [estln[e], arr[e], imp[e], pln[e]]
        cap.set_text(f"t={t:3d}  act={ACT_NAME.get(int(acts[t]),'?'):<5}  |o| P{conf[t,0]:.2f} O{conf[t,1]:.2f}")
        for c_ in cur:
            c_.set_xdata([t, t])
        return arts + cur

    anim = FuncAnimation(fig, upd, frames=T, blit=False)
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", out_name)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    anim.save(out, writer=PillowWriter(fps=fps)); plt.close(fig)
    print(f"saved {out} ({T} frames @ {fps}fps)")


if __name__ == "__main__":
    animate(seed=7, decorrelate=False, out_name="combat_pose.gif")
    animate(seed=300, decorrelate=True, out_name="combat_pose_decorr1.gif")
    animate(seed=21, decorrelate=True, out_name="combat_pose_decorr2.gif")
