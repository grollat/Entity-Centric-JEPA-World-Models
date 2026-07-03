"""
Build-5 IMPROVEMENT GIF: same components as combat_pose_gif but the orientation is read on the build-5
PROTO-OBJECT window (seeded contour-bounded region-grow → whole figure incl. barrel) instead of build-4's
frame-diff motion bbox. Each orientation panel overlays the OLD build-4 read (faint gray) so the fix is
visible: the old read collapses to ~0 on STRAIGHT phases while the proto-object read tracks true heading.
Game overlay uses the proto-object barrel-vector (sign-resolved heading arrow); patch insets show the
proto-object support (the figure the moments are read on). Saves results/combat_pose_improved*.gif.

    python -m portability.combat_pose_improved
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
from sim.combat import CombatConfig
import portability.combat_episodes as ce
from portability.combat_orientation_state import RES, TANK
from portability.combat_agency_floor import proto_mask, _moments_mask, _old_read

W, H = 200.0, 240.0
DW, DH = 320, 384
PSZ = 56; CTX = 16                       # patch inset: FIXED ±CTX-px context window (not a tight mask crop)
ACT_NAME = {NOOP: "NOOP", FIRE: "FIRE", UP: "UP", DOWN: "DOWN", LEFT: "LEFT", RIGHT: "RIGHT"}
ACT_COL = {NOOP: "#888", FIRE: "#e4c441", UP: "#4caf50", DOWN: "#2e7d32", LEFT: "#42a5f5", RIGHT: "#1565c0"}
EST = {0: "cyan", 1: "#ff9800"}; TRUE = {0: "red", 1: "#b8860b"}; NAME = {0: "player", 1: "opponent"}


def _wrap180(d):
    return (d + 90) % 180 - 90


def read_episode(seed, decorrelate, max_steps=150):
    f84, tanks, head, acts, shells = ce.episode(seed, decorrelate=decorrelate, max_steps=max_steps)
    g = CombatCore(CombatConfig(opp_independent=True) if decorrelate else None); g.reset(seed)
    rg = Renderer(g, RES, RES, grayscale=True); rr = Renderer(g, DH, DW, grayscale=False)
    gray, disp = [], []
    for a in acts:
        gray.append(rg.render().copy()); disp.append(rr.render().copy()); g.step(int(a))
    gray = np.array(gray); disp = np.array(disp, np.uint8); T = len(disp)
    thm = np.full((T, 2), np.nan); thb = np.full((T, 2), np.nan); cf = np.zeros((T, 2))
    thold = np.full((T, 2), np.nan)
    pctx = np.zeros((2, T, PSZ, PSZ), np.uint8); pmsk = np.zeros((2, T, PSZ, PSZ), bool)
    for e in range(2):
        for t in range(T):
            cx, cy = tanks[t, e, 0] / W * RES, tanks[t, e, 1] / H * RES
            old = _old_read(gray, t, cx, cy)
            if old is not None:
                thold[t, e] = np.degrees(old[0])
            # FIXED context window ±CTX around the tank (clipped+padded), so the tank is shown in context
            ix, iy = int(round(cx)), int(round(cy)); Hh, Ww = gray[t].shape
            gw = np.zeros((2 * CTX, 2 * CTX), np.uint8); mw = np.zeros((2 * CTX, 2 * CTX), bool)
            m = proto_mask(gray[t], cx, cy)
            for yy in range(2 * CTX):
                for xx in range(2 * CTX):
                    sxp, syp = ix - CTX + xx, iy - CTX + yy
                    if 0 <= sxp < Ww and 0 <= syp < Hh:
                        gw[yy, xx] = gray[t][syp, sxp]
                        if m is not None:
                            mw[yy, xx] = m[syp, sxp]
            pctx[e, t] = np.array(Image.fromarray(gw).resize((PSZ, PSZ), Image.NEAREST))
            pmsk[e, t] = np.array(Image.fromarray(mw.astype(np.uint8)).resize((PSZ, PSZ), Image.NEAREST)).astype(bool)
            if m is None:
                continue
            mo = _moments_mask(gray[t], m)
            if mo is not None:
                thm[t, e], cf[t, e], thb[t, e] = np.degrees(mo[0]), mo[1], np.degrees(mo[2])
    return disp, tanks, head, np.asarray(acts, int), thm, thb, cf, thold, pctx, pmsk


def _rgba(mask, color):
    from matplotlib.colors import to_rgb
    out = np.zeros((*mask.shape, 4)); out[..., :3] = to_rgb(color); out[..., 3] = mask * 0.45
    return out


def animate(seed=300, decorrelate=True, out_name="combat_pose_improved.gif", fps=12):
    disp, tanks, head, acts, thm, thb, cf, thold, pctx, pmsk = read_episode(seed, decorrelate)
    T = len(disp); t_ax = np.arange(T); cmax = max(cf.max(), 1e-3); sx, sy = DW / W, DH / H
    fig = plt.figure(figsize=(10.5, 6.6)); gs = fig.add_gridspec(3, 2, width_ratios=[1.0, 1.3], hspace=0.5, wspace=0.26)
    axg = fig.add_subplot(gs[:, 0]); axop = fig.add_subplot(gs[0, 1]); axoe = fig.add_subplot(gs[1, 1]); axa = fig.add_subplot(gs[2, 1])
    fig.suptitle(f"Combat build-5 IMPROVEMENT: proto-object orientation read (vs build-4 faint gray)  "
                 f"({'decorrelated' if decorrelate else 'vs tracking enemy'})", fontsize=10.5, y=0.985)
    im = axg.imshow(disp[0]); axg.set_xticks([]); axg.set_yticks([])
    cap = axg.text(4, 14, "", color="w", fontsize=8, family="monospace")
    estarr = {}; arr = {}; impg = {}; impm = {}; pln = {}
    for e in range(2):
        estarr[e] = axg.annotate("", xytext=(0, 0), xy=(0, 0), arrowprops=dict(arrowstyle="-|>", color=EST[e], lw=2.4))
        arr[e] = axg.annotate("", xytext=(0, 0), xy=(0, 0), arrowprops=dict(arrowstyle="-|>", color=TRUE[e], lw=1.6, alpha=0.8))
        axp = axg.inset_axes([0.62 if e == 0 else 0.02, 0.62, 0.36, 0.36]); axp.set_xticks([]); axp.set_yticks([])
        axp.set_title(f"{NAME[e]} proto-object (±{CTX}px)", fontsize=6, color=EST[e], pad=1)
        for spn in axp.spines.values():
            spn.set_color(EST[e]); spn.set_linewidth(1.5)
        impg[e] = axp.imshow(pctx[e][0], cmap="gray", vmin=0, vmax=255)         # context window (tank in surround)
        impm[e] = axp.imshow(_rgba(pmsk[e][0], EST[e]))                         # proto-object mask, tinted
        (pln[e],) = axp.plot([], [], "-", color=EST[e], lw=2)
    axg.legend([plt.Line2D([], [], color="cyan", lw=2.4), plt.Line2D([], [], color="red", lw=1.6)],
               ["est heading (barrel-vec)", "true heading"], loc="lower right", fontsize=7, framealpha=0.5)

    cur = []
    for ax, e in [(axop, 0), (axoe, 1)]:
        ax.scatter(t_ax, _wrap180(np.degrees(head[:, e])), s=8, c=TRUE[e], label="true")
        ax.scatter(t_ax, _wrap180(thold[:, e]), s=6, c="#aaaaaa", label="build-4 (motion-bbox)")
        ax.scatter(t_ax, _wrap180(thm[:, e]), s=8, c=EST[e], edgecolors="k", linewidths=0.2, label="build-5 (proto-obj)")
        cur.append(ax.axvline(0, color="k", lw=1)); ax.set_ylim(-95, 95); ax.set_xlim(0, T)
        ax.set_ylabel("θ axis (°)", fontsize=8); ax.set_title(f"{NAME[e]} orientation (mod 180°)", fontsize=9)
        ax.legend(fontsize=6, loc="upper right", ncol=3)
    for t in range(T):
        axa.scatter(t, acts[t], s=20, c=ACT_COL.get(int(acts[t]), "#888"))
    cur.append(axa.axvline(0, color="k", lw=1))
    axa.set_yticks(sorted(ACT_NAME)); axa.set_yticklabels([ACT_NAME[k] for k in sorted(ACT_NAME)], fontsize=7)
    axa.set_xlim(0, T); axa.set_xlabel("frame"); axa.set_title("player action stream", fontsize=9)

    def upd(t):
        im.set_data(disp[t]); arts = [im, cap]
        for e in range(2):
            px, py = tanks[t, e, 0] * sx, tanks[t, e, 1] * sy; L = TANK * sx * 1.7
            al = 0.2 + 0.8 * min(1.0, cf[t, e] / cmax)
            tb = np.radians(thb[t, e]) if not np.isnan(thb[t, e]) else 0.0
            estarr[e].set_position((px, py)); estarr[e].xy = (px + np.cos(tb) * L, py + np.sin(tb) * L)
            estarr[e].arrow_patch.set_alpha(al)
            ch, sh = np.cos(head[t, e]), np.sin(head[t, e]); arr[e].set_position((px, py)); arr[e].xy = (px + ch * L, py + sh * L)
            impg[e].set_data(pctx[e][t]); impm[e].set_data(_rgba(pmsk[e][t], EST[e]))
            c = PSZ / 2; pl = PSZ * 0.32; tm = np.radians(thm[t, e]) if not np.isnan(thm[t, e]) else 0.0
            pln[e].set_data([c - np.cos(tm) * pl, c + np.cos(tm) * pl], [c - np.sin(tm) * pl, c + np.sin(tm) * pl]); pln[e].set_alpha(al)
            arts += [estarr[e], arr[e], impg[e], impm[e], pln[e]]
        cap.set_text(f"t={t:3d}  act={ACT_NAME.get(int(acts[t]),'?'):<5}  |o| P{cf[t,0]:.2f} O{cf[t,1]:.2f}")
        for c_ in cur:
            c_.set_xdata([t, t])
        return arts + cur

    anim = FuncAnimation(fig, upd, frames=T, blit=False)
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", out_name)
    anim.save(out, writer=PillowWriter(fps=fps)); plt.close(fig)
    print(f"saved {out} ({T} frames @ {fps}fps)")


if __name__ == "__main__":
    animate(seed=300, decorrelate=True, out_name="combat_pose_improved.gif")
    animate(seed=7, decorrelate=False, out_name="combat_pose_improved_game.gif")
