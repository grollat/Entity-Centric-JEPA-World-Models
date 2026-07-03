"""
Combat SOLID-BASE GIF — validate the foundation before the planner: the blob-MOT tracks every mover (tanks +
shells, Gate 1), the variable-count model rolls their positions forward (Gate 2), and the build-7 head rolls the
player heading (rotation). Overlaid on the game, with a predicted-trajectory ghost per mover and heading arrows
(true vs predicted) — so we can SEE the tracking + position + rotation prediction work end to end.

    python -m portability.combat_base_gif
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
from sim import CombatCore, Renderer, LEFT, RIGHT
import portability.combat_orientation_state as cos
import portability.combat_episodes as ce
from portability.combat_shells import AIM_CFG
from portability.combat_blob_mot import BlobMOT
from portability.combat_vc import _model_vc, mot_to_slots, NS, CKPT as VC_CKPT
from portability.combat_orientation_state import ori_tensor
from portability.combat_agency_endtoend import NORM_A
from portability.combat_core import _model_head, STACK, STRIDE, N_DYNAMIC

HERE = os.path.dirname(os.path.abspath(__file__)); HEAD_CKPT = os.path.join(HERE, "entity_jepa_combat_head.pt")
W, H = 200.0, 240.0; DW, DH = 300, 360; RES = 200


def _ridge(X, Y, lam=10.0):
    A = np.hstack([X, np.ones((len(X), 1))]); return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Y)


@torch.no_grad()
def build(seed=300, max_steps=140, Hroll=4):
    dev = cos.get_device()
    mvc = _model_vc(dev); mvc.load_state_dict(torch.load(VC_CKPT, map_location=dev)["model"]); mvc.eval()
    mh = _model_head(dev); mh.load_state_dict(torch.load(HEAD_CKPT, map_location=dev)["model"]); mh.eval()
    f, tanks, head, a, _ = ce.episode(seed, decorrelate=False, policy="aim", max_steps=max_steps)
    fr = f.astype(np.float32) / 255.0
    # hi-res colour display + hi-res grayscale (for the pixel-orientation read), same AIM_CFG trajectory
    gd = CombatCore(AIM_CFG()); gd.reset(seed); rr = Renderer(gd, DH, DW, grayscale=False)
    g2c = CombatCore(AIM_CFG()); g2c.reset(seed); r2 = Renderer(g2c, RES, RES, grayscale=True)
    disp, f2 = [], []
    for act in a:
        disp.append(rr.render().copy()); f2.append(r2.render().copy()); gd.step(int(act)); g2c.step(int(act))
    disp = np.array(disp); f2 = np.array(f2, np.uint8)
    # blob-MOT tracks + variable-count slots
    mot = BlobMOT(max_tracks=NS); per = mot.track(f); pos, pres = mot_to_slots(per)
    Z = {}
    for t in range(STACK, len(f) - 1):
        stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
        Z[t] = mvc.bind_cond(torch.from_numpy(stk).float()[None].to(dev), torch.from_numpy(pos[t]).float()[None].to(dev),
                             present=torch.from_numpy(pres[t]).float()[None].to(dev))[0].cpu().numpy()
    # slot→position readout (present slots → their MOT sim position)
    Zc, Pc = [], []
    for t in Z:
        for s in range(NS):
            if pres[t, s] > 0.5:
                Zc.append(Z[t][s]); Pc.append([(pos[t, s, 0] + 1) / 2 * W, (pos[t, s, 1] + 1) / 2 * H])
    ro = _ridge(np.array(Zc), np.array(Pc)); dp = lambda z: np.concatenate([z, [1.0]]) @ ro
    out = dict(disp=disp, acts=np.asarray(a, int), tanks=tanks, head=head, per=per, T=len(f),
               roll={}, head_pred=np.full(len(f), np.nan), head_true=np.full(len(f), np.nan))
    sx, sy = DW / W, DH / H
    for t in range(STACK + 1, len(f) - Hroll - 1):
        ZS = [np.stack([Z[t - 1][k] for k in range(NS)]), np.stack([Z[t][k] for k in range(NS)])]   # 2-frame window
        pr = torch.from_numpy(pres[t]).float()[None].to(dev); dec = {s: [] for s in range(NS) if pres[t, s] > 0.5}
        for h in range(Hroll):
            w = torch.from_numpy(np.stack(ZS[-2:])).float()[None].to(dev)
            nz = ZS[-1] + mvc.predictor(w, torch.tensor([int(a[min(t + h, len(a) - 1)])]).to(dev), present=pr)[0].cpu().numpy()
            ZS.append(nz)
            for s in dec:
                dec[s].append(dp(nz[s]))
        out["roll"][t] = {s: np.array(v) for s, v in dec.items()}
    # player heading rollout via the build-7 head — PROPER proto-object read at the accurate blob-MOT position
    from portability.combat_agency_endtoend import proto_read_slot
    ppos = np.zeros((len(f), 2))
    for t in range(len(f)):
        cand = [(np.hypot((pos[t, s, 0] + 1) / 2 * W - tanks[t, 0, 0], (pos[t, s, 1] + 1) / 2 * H - tanks[t, 0, 1]), s)
                for s in range(NS) if pres[t, s] > 0.5 and Z.get(t) is not None]
        if cand:
            s = min(cand)[1]; ppos[t] = [(pos[t, s, 0] + 1) / 2 * W, (pos[t, s, 1] + 1) / 2 * H]
        elif t > 0:
            ppos[t] = ppos[t - 1]
    _, orip = proto_read_slot(f2, ppos)
    for t in range(STACK + 1, len(f) - 1):
        o = orip[t]
        if np.linalg.norm(o) < 1e-4:
            continue
        dop = (orip[t] - orip[t - 1])[None]
        do = mh.predict_ori(torch.from_numpy(o[None]).float()[None].to(dev), torch.tensor([int(a[min(t, len(a) - 1)])]).to(dev),
                            do_prev=torch.from_numpy(dop).float()[None].to(dev))[0, 0].cpu().numpy()
        out["head_pred"][t] = np.degrees(0.5 * np.arctan2(*(o + do)[::-1]))
        out["head_true"][t] = np.degrees(0.5 * np.arctan2(np.sin(2 * head[t, 0]), np.cos(2 * head[t, 0])))
    return out


def _o_at(frame, psim, R=10):
    cx, cy = psim[0] / W * RES, psim[1] / H * RES
    x0, x1 = max(0, int(cx - R)), min(RES, int(cx + R)); y0, y1 = max(0, int(cy - R)), min(RES, int(cy + R))
    sub = frame[y0:y1, x0:x1].astype(np.float64)
    if sub.sum() < 1e-6 or sub.shape[0] < 3 or sub.shape[1] < 3:
        return np.zeros(2)
    ys, xs = np.mgrid[y0:y1, x0:x1]; wsum = sub / sub.sum(); mx = (wsum * xs).sum(); my = (wsum * ys).sum()
    m20 = (wsum * (xs - mx) ** 2).sum(); m02 = (wsum * (ys - my) ** 2).sum(); m11 = (wsum * (xs - mx) * (ys - my)).sum()
    tr = m20 + m02 + 1e-6; aniso = np.hypot(m20 - m02, 2 * m11) / tr
    th = 0.5 * np.arctan2(2 * m11 / tr, (m20 - m02) / tr)
    return np.array([NORM_A * np.cos(2 * th), NORM_A * np.sin(2 * th)]) if aniso > 0.05 else np.zeros(2)


def animate(seed=300, out_name="combat_base.gif", fps=10):
    d = build(seed); disp = d["disp"]; T = d["T"]; acts = d["acts"]; sx, sy = DW / W, DH / H
    fig = plt.figure(figsize=(9, 6)); gs = fig.add_gridspec(3, 1, height_ratios=[5, 1.3, 1.0], hspace=0.4)
    axg = fig.add_subplot(gs[0]); axh = fig.add_subplot(gs[1]); axa = fig.add_subplot(gs[2])
    fig.suptitle("Combat SOLID BASE — blob-MOT tracking + variable-count position rollout + heading", fontsize=11)
    im = axg.imshow(disp[STACK]); axg.set_xticks([]); axg.set_yticks([])
    cap = axg.text(4, 14, "", color="w", fontsize=8, family="monospace")
    axg.legend([plt.Line2D([], [], marker="o", mfc="none", mec="cyan", ls="", ms=8),
                plt.Line2D([], [], marker="o", mfc="none", mec="#e4c441", ls="", ms=6),
                plt.Line2D([], [], color="magenta", lw=1.4),
                plt.Line2D([], [], color="red", lw=1.6)],
               ["tank track (blob-MOT)", "shell track (blob-MOT)", "VC position rollout (pred)", "true heading"],
               loc="lower right", fontsize=6, framealpha=0.6, labelcolor="w", facecolor="#222")
    t_ax = np.arange(T)
    axh.scatter(t_ax, d["head_true"], s=8, c="red", label="true heading")
    axh.scatter(t_ax, d["head_pred"], s=8, c="cyan", edgecolors="k", linewidths=0.2, label="head pred")
    for t in range(T):
        if acts[min(t, len(acts) - 1)] in (LEFT, RIGHT):
            axh.axvspan(t - .5, t + .5, color="#42a5f5", alpha=0.12)
    vh = axh.axvline(STACK, color="k", lw=1); axh.set_ylim(-95, 95); axh.set_xlim(0, T)
    axh.set_ylabel("player\nheading°", fontsize=7); axh.legend(fontsize=6, loc="upper right", ncol=2)
    acol = {0: "#888", 1: "#e4c441", 2: "#4caf50", 3: "#2e7d32", 4: "#42a5f5", 5: "#1565c0"}
    for t in range(T):
        axa.axvspan(t, t + 1, color=acol.get(acts[min(t, len(acts) - 1)], "#888"))
    va = axa.axvline(STACK, color="k", lw=1.5); axa.set_xlim(0, T); axa.set_yticks([]); axa.set_xlabel("frame"); axa.set_title("action", fontsize=7)
    arts = []

    def upd(t):
        im.set_data(disp[t]); [a.remove() for a in arts]; arts.clear()
        for (tid, p, reg) in (d["per"][t] if t < len(d["per"]) else []):
            x, y = p[0] / 84 * DW, p[1] / 84 * DH; c = "cyan" if reg >= 10 else "#e4c441"
            arts.append(axg.add_patch(plt.Circle((x, y), 7 if reg >= 10 else 4, fill=False, ec=c, lw=1.6)))
        for s, pts in d["roll"].get(t, {}).items():
            xs = pts[:, 0] * sx; ys = pts[:, 1] * sy
            arts.append(axg.plot(xs, ys, "-", color="magenta", lw=1.3, alpha=0.8)[0])
            arts.append(axg.plot(xs[-1], ys[-1], "x", color="magenta", ms=6)[0])
        for e in range(2):                                                          # true heading arrows
            px, py = d["tanks"][t, e, 0] * sx, d["tanks"][t, e, 1] * sy; th = d["head"][t, e]
            arts.append(axg.annotate("", (px + np.cos(th) * 20, py + np.sin(th) * 20), (px, py),
                                     arrowprops=dict(arrowstyle="-|>", color="red", lw=1.6)))
        cap.set_text(f"t={t}")
        vh.set_xdata([t, t]); va.set_xdata([t, t])
        return arts + [im, cap, vh, va]

    anim = FuncAnimation(fig, upd, frames=range(STACK, T - 5), blit=False)
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", out_name)
    anim.save(out, writer=PillowWriter(fps=fps)); plt.close(fig); print(f"saved {out}")


if __name__ == "__main__":
    animate()
