"""
Combat PREDICTION rollout GIF (the diagnostic): the end-to-end model predicts next-state from action, and we
overlay BOTH translation (position) and ROTATION (heading) predictions vs ground truth — and vs a constant-
velocity (CV) baseline. The capstone showed the model ≈ CV on orientation; this GIF makes WHERE that happens
visible (esp. at turn-onsets, where true heading jumps and a good action-conditioned predictor must beat CV).

Per frame t (1-step prediction of t+1, belief-routed action — NO oracle):
  • read   θ_read = decode(Z[t])            (the orientation the model perceives — accurate, build-5)
  • model  θ_pred = decode(Z[t] + predictor([Z[t-1],Z[t]], a[t], route=belief))
  • CV     θ_cv   = θ_read[t] + (θ_read[t]-θ_read[t-1])
  • true   head[t+1]
Same for position. Game overlay shows the model's predicted-next pose (ghost) vs true.

    python -m portability.combat_pred_gif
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
from scipy.optimize import linear_sum_assignment
from sim import CombatCore, Renderer, LEFT, RIGHT, UP, DOWN, FIRE, NOOP
from sim.combat import CombatConfig
import portability.combat_episodes as ce
import portability.combat_orientation_state as cos
from portability.combat_redundancy import _render2x
from portability.combat_agency_endtoend import belief_and_ori, CKPT
from portability.combat_core import _r2, STACK, STRIDE, N_DYNAMIC

W, H = 200.0, 240.0
DW, DH = 300, 360
ACT_NAME = {NOOP: "NOOP", FIRE: "FIRE", UP: "UP", DOWN: "DOWN", LEFT: "LEFT", RIGHT: "RIGHT"}
ACT_COL = {NOOP: "#888", FIRE: "#e4c441", UP: "#4caf50", DOWN: "#2e7d32", LEFT: "#42a5f5", RIGHT: "#1565c0"}
NAME = {0: "player", 1: "opponent"}


def _ridge(X, Y, lam=1.0):
    A = np.hstack([X, np.ones((len(X), 1))]); return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Y)


def _wrap180(d):
    return (d + 90) % 180 - 90


@torch.no_grad()
def build(seed=300, decorrelate=True, max_steps=150):
    dev = cos.get_device(); sd = cos.cc._seed(dev)
    m = cos._model(dev); m.load_state_dict(torch.load(CKPT, map_location=dev)["model"]); m.eval()
    f84, tanks, head, acts, shells = ce.episode(seed, decorrelate=decorrelate, max_steps=max_steps)
    g = CombatCore(CombatConfig(opp_independent=True) if decorrelate else None); g.reset(seed)
    rr = Renderer(g, DH, DW, grayscale=False); disp = []
    for a in acts:
        disp.append(rr.render().copy()); g.step(int(a))
    disp = np.array(disp, np.uint8)
    fr = f84.astype(np.float32) / 255.0; sp = sd.seed_positions(fr, acts, N_DYNAMIC); g2 = _render2x(seed, acts)
    route, ori, P = belief_and_ori(sp, g2, acts)
    idx = list(range(STACK, len(f84) - 1)); Z = []
    for t in idx:
        stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
        Z.append(m.bind_cond(torch.from_numpy(stk).float()[None].to(dev), torch.from_numpy(sp[t]).float()[None].to(dev),
                 ori=torch.from_numpy(ori[t]).float()[None].to(dev))[0].cpu().numpy())
    Z = np.array(Z); idx = np.array(idx)
    # match slots->tanks (R²), fit slot->position and slot->orientation-tensor readouts
    tn = np.stack([tanks[idx, :, 0] / W * 2 - 1, tanks[idx, :, 1] / H * 2 - 1], -1)
    R = np.array([[_r2(Z[:, s], tn[:, e]) for e in range(2)] for s in range(N_DYNAMIC)])
    ri, ci = linear_sum_assignment(-R); s2e = {int(s): int(e) for s, e in zip(ri, ci)}
    pos_ro = {s: _ridge(Z[:, s], tanks[idx, s2e[s], :2]) for s in s2e}
    o_ro = {s: _ridge(Z[:, s], ori[idx, s2e[s]]) for s in s2e}
    dp = lambda s, z: np.concatenate([z, [1.0]]) @ pos_ro[s]
    do = lambda s, z: np.concatenate([z, [1.0]]) @ o_ro[s]
    T = len(idx)
    out = dict(disp=disp, idx=idx, tanks=tanks, head=head, acts=np.asarray(acts, int), s2e=s2e,
               read_h={}, pred_h={}, cv_h={}, true_h={}, pred_pos={}, true_pos={}, perr={}, cverr={})
    for s, e in s2e.items():
        rh = np.array([np.degrees(0.5 * np.arctan2(*do(s, Z[j][s])[::-1])) for j in range(T)])  # decoded heading axis
        ph = np.full(T, np.nan); cvh = np.full(T, np.nan); pp = np.full((T, 2), np.nan)
        pe = np.full(T, np.nan); ce_ = np.full(T, np.nan)
        for j in range(1, T - 1):
            ti = idx[j]; r = torch.from_numpy(route[min(ti, len(route) - 1)]).float()[None].to(dev)
            win = torch.from_numpy(np.stack([Z[j - 1], Z[j]])).float()[None].to(dev)
            zt = Z[j] + m.predictor(win, torch.tensor([int(acts[min(ti, len(acts) - 1)])]).to(dev), route=r)[0].cpu().numpy()
            ph[j] = np.degrees(0.5 * np.arctan2(*do(s, zt[s])[::-1]))
            cvh[j] = rh[j] + (rh[j] - rh[j - 1])
            pp[j] = dp(s, zt[s]); tp = tanks[min(ti + 1, len(tanks) - 1), e, :2]
            pe[j] = np.hypot(pp[j, 0] - tp[0], pp[j, 1] - tp[1])
            cvpos = dp(s, Z[j][s]) + (dp(s, Z[j][s]) - dp(s, Z[j - 1][s])); ce_[j] = np.hypot(cvpos[0] - tp[0], cvpos[1] - tp[1])
        out["read_h"][e] = rh; out["pred_h"][e] = ph; out["cv_h"][e] = cvh
        out["true_h"][e] = _wrap180(np.degrees(head[idx, e])); out["pred_pos"][e] = pp; out["perr"][e] = pe; out["cverr"][e] = ce_
    return out


def animate(seed=300, decorrelate=True, out_name="combat_pred.gif", fps=10):
    d = build(seed, decorrelate); disp = d["disp"]; idx = d["idx"]; T = len(idx); t_ax = np.arange(T)
    sx, sy = DW / W, DH / H; acts = d["acts"]
    fig = plt.figure(figsize=(11, 6.6)); gs = fig.add_gridspec(3, 2, width_ratios=[0.95, 1.35], hspace=0.55, wspace=0.25)
    axg = fig.add_subplot(gs[:, 0]); axp = fig.add_subplot(gs[0, 1]); axo = fig.add_subplot(gs[1, 1]); axe = fig.add_subplot(gs[2, 1])
    fig.suptitle("Combat next-state PREDICTION (1-step, belief-routed): heading & position — model vs true vs CV", fontsize=11, y=0.98)
    im = axg.imshow(disp[idx[0]]); axg.set_xticks([]); axg.set_yticks([]); cap = axg.text(4, 12, "", color="w", fontsize=8, family="monospace")
    parr = {}; tarr = {}; pdot = {}
    EC = {0: "cyan", 1: "#ff9800"}
    for e in range(2):
        tarr[e] = axg.annotate("", (0, 0), (0, 0), arrowprops=dict(arrowstyle="-|>", color="red" if e == 0 else "white", lw=1.6, alpha=0.85))
        parr[e] = axg.annotate("", (0, 0), (0, 0), arrowprops=dict(arrowstyle="-|>", color=EC[e], lw=2.3, ls="--"))
        (pdot[e],) = axg.plot([], [], "o", color=EC[e], ms=5, mfc="none")
    axg.legend([plt.Line2D([], [], color="red", lw=1.6), plt.Line2D([], [], color="cyan", lw=2.3, ls="--")],
               ["true heading", "model pred next pose"], loc="lower right", fontsize=7, framealpha=0.5)
    cur = []
    for ax, e, ttl in [(axp, 0, "player heading pred (°, mod180)"), (axo, 1, "opponent heading pred (°, mod180)")]:
        ax.scatter(t_ax, d["true_h"][e], s=9, c="red" if e == 0 else "#b8860b", label="true(t+1)")
        ax.scatter(t_ax, d["pred_h"][e], s=9, c=EC[e], edgecolors="k", linewidths=0.2, label="model pred")
        ax.scatter(t_ax, d["cv_h"][e], s=6, c="#999", label="CV pred")
        cur.append(ax.axvline(0, color="k", lw=1)); ax.set_ylim(-95, 95); ax.set_xlim(0, T); ax.set_title(ttl, fontsize=9)
        ax.legend(fontsize=6, loc="upper right", ncol=3)
        for t in range(T):                                                     # rotation-action ticks
            if acts[min(idx[t], len(acts) - 1)] in (LEFT, RIGHT):
                ax.axvspan(t - 0.5, t + 0.5, color="#42a5f5", alpha=0.10)
    axe.plot(t_ax, d["perr"][0], color="cyan", lw=1.2, label="player pos-err (model)")
    axe.plot(t_ax, d["cverr"][0], color="#999", lw=1.0, ls="--", label="player pos-err (CV)")
    axe.plot(t_ax, d["perr"][1], color="#ff9800", lw=1.2, label="opp pos-err (model)")
    cur.append(axe.axvline(0, color="k", lw=1)); axe.set_xlim(0, T); axe.set_xlabel("frame"); axe.set_title("position prediction error (sim px)", fontsize=9)
    axe.legend(fontsize=6, loc="upper right", ncol=3)

    def upd(t):
        ti = idx[t]; im.set_data(disp[ti]); arts = [im, cap]
        for s, e in d["s2e"].items():
            px, py = d["tanks"][ti, e, 0] * sx, d["tanks"][ti, e, 1] * sy; L = 16
            ch, sh = np.cos(d["head"][ti, e]), np.sin(d["head"][ti, e])
            tarr[e].set_position((px, py)); tarr[e].xy = (px + ch * L, py + sh * L)
            pp = d["pred_pos"][e][t]
            if not np.isnan(pp[0]):
                ppx, ppy = pp[0] * sx, pp[1] * sy; th = np.radians(d["pred_h"][e][t])
                pdot[e].set_data([ppx], [ppy]); parr[e].set_position((ppx, ppy)); parr[e].xy = (ppx + np.cos(th) * L, ppy + np.sin(th) * L)
            arts += [tarr[e], parr[e], pdot[e]]
        cap.set_text(f"t={ti:3d} act={ACT_NAME.get(int(acts[min(ti,len(acts)-1)]),'?')}")
        for c_ in cur:
            c_.set_xdata([t, t])
        return arts + cur

    anim = FuncAnimation(fig, upd, frames=T, blit=False)
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", out_name)
    anim.save(out, writer=PillowWriter(fps=fps)); plt.close(fig)
    print(f"saved {out} ({T} frames)")


if __name__ == "__main__":
    animate(seed=300, decorrelate=True, out_name="combat_pred.gif")
    animate(seed=7, decorrelate=False, out_name="combat_pred_game.gif")
