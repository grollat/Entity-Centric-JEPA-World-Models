"""
Combat build-7 deliverable 2 — PREDICTION GIF for the orientation head (like the Pong/Breakout rollout GIFs).
Per frame t the head predicts the NEXT heading from the action (pixels-only: o_t from the proto-object read, Δo
from predict_ori(o_t, a_t, route)); we overlay the predicted next heading vs TRUE vs constant-velocity (CV).
The money shot is a turn ONSET: the head swings to the turn direction the instant the LEFT/RIGHT action fires,
while CV keeps coasting the pre-turn heading.

    python -m portability.combat_head_gif
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from sim import CombatCore, Renderer, LEFT, RIGHT, UP, DOWN, FIRE, NOOP
from sim.combat import CombatConfig
import portability.combat_episodes as ce
import portability.combat_orientation_state as cos
from portability.combat_redundancy import _render2x
from portability.combat_agency_endtoend import belief_and_ori, _player_slot
from portability.combat_core import _model_head, STACK, N_DYNAMIC

HERE = os.path.dirname(os.path.abspath(__file__)); HEAD_CKPT = os.path.join(HERE, "entity_jepa_combat_head.pt")
dev = cos.get_device(); seed = cos.cc._seed(dev)
W, H = 200.0, 240.0; DW, DH = 300, 360
ACT_NAME = {NOOP: "NOOP", FIRE: "FIRE", UP: "UP", DOWN: "DOWN", LEFT: "LEFT", RIGHT: "RIGHT"}


def _theta(o):                                   # o-tensor [cos2θ,sin2θ]·A → axis heading (deg, mod-180)
    return np.degrees(0.5 * np.arctan2(o[1], o[0]))


@torch.no_grad()
def build(seed_id=300, decorrelate=True, max_steps=150):
    m = _model_head(dev); m.load_state_dict(torch.load(HEAD_CKPT, map_location=dev)["model"]); m.eval()
    f, tanks, head, a, sh = ce.episode(seed_id, decorrelate=decorrelate, max_steps=max_steps)
    fr = f.astype(np.float32) / 255.0; sp = seed.seed_positions(fr, a, N_DYNAMIC); g2 = _render2x(seed_id, a)
    route, ori, P = belief_and_ori(sp, g2, a); ps = _player_slot(sp, tanks)
    # hi-res colour display
    g = CombatCore(CombatConfig(opp_independent=True) if decorrelate else None); g.reset(seed_id)
    rr = Renderer(g, DH, DW, grayscale=False); disp = []
    for act in a:
        disp.append(rr.render().copy()); g.step(int(act))
    disp = np.array(disp, np.uint8)
    T = len(f); pred_h = np.full(T, np.nan); cv_h = np.full(T, np.nan); true_h = np.full(T, np.nan)
    for t in range(STACK, T - 1):
        s = ps[t]; o_t = ori[t, s]
        if np.linalg.norm(o_t) < 1e-4:
            continue
        r = torch.from_numpy(route[min(t, len(route) - 1)]).float()[None].to(dev)
        dprev = torch.from_numpy(ori[t] - ori[t - 1]).float()[None].to(dev)
        do = m.predict_ori(torch.from_numpy(ori[t]).float()[None].to(dev), torch.tensor([int(a[min(t, len(a) - 1)])]).to(dev),
                           route=r, do_prev=dprev)[0, s].cpu().numpy()
        pred_h[t] = _theta(o_t + do)
        cv_h[t] = _theta(o_t + (ori[t, s] - ori[t - 1, s]))
        true_h[t] = _theta(ori[t + 1, s])
    return dict(disp=disp, tanks=tanks, head=head, acts=np.asarray(a, int), ps=ps,
                pred_h=pred_h, cv_h=cv_h, true_h=true_h, T=T)


def animate(seed_id=300, decorrelate=True, out_name="combat_head_pred.gif", fps=10):
    d = build(seed_id, decorrelate); disp = d["disp"]; T = d["T"]; acts = d["acts"]; t_ax = np.arange(T)
    sx, sy = DW / W, DH / H
    fig = plt.figure(figsize=(10.5, 5.6)); gs = fig.add_gridspec(2, 2, width_ratios=[0.9, 1.4], height_ratios=[3, 1], hspace=0.35, wspace=0.22)
    axg = fig.add_subplot(gs[:, 0]); axh = fig.add_subplot(gs[0, 1]); axa = fig.add_subplot(gs[1, 1])
    fig.suptitle("Combat — HEAD next-heading prediction (1-step, action-driven): head vs true vs CV", fontsize=11)
    im = axg.imshow(disp[STACK]); axg.set_xticks([]); axg.set_yticks([])
    cap = axg.text(4, 13, "", color="w", fontsize=9, family="monospace")
    tarr = axg.annotate("", (0, 0), (0, 0), arrowprops=dict(arrowstyle="-|>", color="red", lw=2.0))
    parr = axg.annotate("", (0, 0), (0, 0), arrowprops=dict(arrowstyle="-|>", color="cyan", lw=2.4, ls="--"))
    axg.legend([plt.Line2D([], [], color="red", lw=2), plt.Line2D([], [], color="cyan", lw=2.4, ls="--")],
               ["true heading", "head pred next"], loc="lower right", fontsize=8, framealpha=0.5)
    axh.scatter(t_ax, d["true_h"], s=11, c="red", label="true(t+1)")
    axh.scatter(t_ax, d["pred_h"], s=11, c="cyan", edgecolors="k", linewidths=0.2, label="head pred")
    axh.scatter(t_ax, d["cv_h"], s=7, c="#999", label="CV pred")
    for t in range(T):
        if acts[min(t, len(acts) - 1)] in (LEFT, RIGHT):
            axh.axvspan(t - 0.5, t + 0.5, color="#42a5f5", alpha=0.12)
    vh = axh.axvline(STACK, color="k", lw=1); axh.set_ylim(-95, 95); axh.set_xlim(0, T)
    axh.set_ylabel("player heading (°, mod180)"); axh.legend(fontsize=7, loc="upper right", ncol=3)
    axh.text(0.01, 0.02, "blue band = LEFT/RIGHT action (turn)", transform=axh.transAxes, fontsize=6, color="#1565c0")
    acol = {NOOP: "#888", FIRE: "#e4c441", UP: "#4caf50", DOWN: "#2e7d32", LEFT: "#42a5f5", RIGHT: "#1565c0"}
    axa.imshow(np.array([[0]]), aspect="auto", extent=[0, T, 0, 1], cmap="Greys", vmin=0, vmax=1)
    for t in range(T):
        axa.axvspan(t, t + 1, color=acol.get(acts[min(t, len(acts) - 1)], "#888"))
    va = axa.axvline(STACK, color="k", lw=1.5); axa.set_xlim(0, T); axa.set_yticks([]); axa.set_xlabel("frame")
    axa.set_title("action", fontsize=8)

    def upd(t):
        im.set_data(disp[t]); s = d["ps"][min(t, len(d["ps"]) - 1)]
        px, py = d["tanks"][t, 0, 0] * sx, d["tanks"][t, 0, 1] * sy; Ln = 20
        thn = np.radians(d["head"][t, 0])
        tarr.set_position((px, py)); tarr.xy = (px + np.cos(thn) * Ln, py + np.sin(thn) * Ln)
        if not np.isnan(d["pred_h"][t]):
            thp = np.radians(d["pred_h"][t])
            parr.set_position((px, py)); parr.xy = (px + np.cos(thp) * Ln, py + np.sin(thp) * Ln)
        cap.set_text(f"t={t:3d}  act={ACT_NAME.get(int(acts[min(t,len(acts)-1)]),'?')}")
        vh.set_xdata([t, t]); va.set_xdata([t, t])
        return [im, cap, tarr, parr, vh, va]

    anim = FuncAnimation(fig, upd, frames=range(STACK, T - 1), blit=False)
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", out_name)
    anim.save(out, writer=PillowWriter(fps=fps)); plt.close(fig)
    print(f"saved {out} ({T - STACK - 1} frames)")


if __name__ == "__main__":
    animate(seed_id=300, decorrelate=True, out_name="combat_head_pred.gif")
    animate(seed_id=7, decorrelate=False, out_name="combat_head_pred_game.gif")
