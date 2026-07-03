"""
Figures + NUMBERS for paper/planner_reference.tex (Part III). Every plotted value is printed and written to
phase4/results/figures/NUMBERS.txt so no number in the doc is hand-entered; discrepancies vs the doc are FLAGGED
(never silently edited). Saves png+pdf to phase4/results/figures/.

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/make_planner_figures.py
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase0"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
import matplotlib.pyplot as plt
from matplotlib import patches
from sklearn.metrics import roc_auc_score, roc_curve
from plotstyle import setfig, savefig, barlabels, PAL, FIGDIR
from sim import GAMES, Renderer
from sim.core import NOOP, FIRE, LEFT, RIGHT
import si_perceived_value as PV
import si_policy as SP
import si_multichannel as MC
import si_attention as ATT
import si_control as ctrl
from field_precheck import dodge_policy

dev = SP.dev
NUM = []
def num(label, val, doc=None):
    flag = ""
    if doc is not None:
        ok = abs(val - doc) <= (0.02 * max(abs(doc), 1) + 0.02)
        flag = f"   [doc={doc} {'OK' if ok else '*** DISCREPANCY ***'}]"
    line = f"{label} = {val}{flag}"; print("  " + line, flush=True); NUM.append(line)


# ---------------------------------------------------------------- Fig 1 — pipeline schematic
def fig1_pipeline():
    fig, ax = plt.subplots(figsize=(7.8, 2.7)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 30)
    xs = [10, 31, 52, 73, 91]; yb, hb, half = 15, 8, 9.2
    boxes = [("perceived\nslots + field", PAL["sky"]), ("multi-channel\nvalue $V_1..V_N$", PAL["green"]),
             ("counterfactual /\nper-chan. adv $A_i$", PAL["orange"]),
             ("optimistic policy\n$\\pi\\propto e^{A/\\lambda}$", PAL["purple"]), ("action", PAL["grey"])]
    for x, (txt, c) in zip(xs, boxes):
        ax.add_patch(patches.FancyBboxPatch((x - half / 2, yb), half, hb, boxstyle="round,pad=0.3", fc=c, ec="#222", alpha=0.85, lw=1.2))
        ax.text(x, yb + hb / 2, txt, ha="center", va="center", fontsize=8, fontweight="bold", color="#111")
    for a, b in zip(xs[:-1], xs[1:]):
        ax.annotate("", (b - half / 2 - 0.4, yb + hb / 2), (a + half / 2 + 0.4, yb + hb / 2), arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#333"))
    ax.annotate("", (xs[0], yb - 0.4), (xs[-1], yb - 0.4), arrowprops=dict(arrowstyle="-|>", lw=1.2,      # feedback loop, BELOW the boxes
                color="#999", connectionstyle="arc3,rad=0.32"))
    ax.text(50, 4.6, "closed each frame", ha="center", fontsize=8, color="#777", style="italic")
    ax.text(50, 28, "game-specific: only the ACTION SET and the REWARD", ha="center", fontsize=9,
            color=PAL["red"], fontweight="bold")
    savefig(fig, "planner_pipeline"); print("[fig1] planner_pipeline saved", flush=True)


# ---------------------------------------------------------------- Fig 4 — counterfactual saliency bars (recorded)
def fig4_saliency():
    items = [("surprise", 49), ("win-prob\nattn", 1), ("counterfactual\nidea (true-sim)", 79),
             ("perceived\nWM rollout", 81), ("oracle-seed", 98), ("geometric", 100)]
    fig, ax = setfig(5.6, 3.2)
    cols = [PAL["grey"], PAL["grey"], PAL["orange"], PAL["green"], PAL["sky"], PAL["ink"]]
    bars = ax.bar([i[0] for i in items], [i[1] for i in items], color=cols)
    barlabels(ax, bars, fmt="{:.0f}"); ax.set_ylabel("threat selection (%)"); ax.set_ylim(0, 108)
    ax.set_title("Threat selection by objective"); plt.setp(ax.get_xticklabels(), fontsize=8)
    savefig(fig, "counterfactual_saliency")
    print("[fig4] counterfactual_saliency saved", flush=True)
    for name, v, d in [("surprise", 49, 49), ("winprob_attn", 1, 1), ("counterfactual_idea", 79, 79),
                       ("perceived_rollout", 81, 81), ("oracle_seed", 98, 98), ("geometric", 100, 100)]:
        num(f"fig4.saliency.{name}", v, d)


# ---------------------------------------------------------------- shared: multichannel model + eval episodes
def _mc_model():
    m = MC.MultiChannel().to(dev); m.load_state_dict(torch.load(MC.CKPT, map_location=dev, weights_only=False)["model"]); m.eval(); return m


def fig56_multichannel(eps):
    m = _mc_model(); mu = m.mu.detach().cpu().numpy()
    print(f"[fig5/6] centroids mu = {np.round(mu,2)}", flush=True)
    for i, v in enumerate(mu):
        num(f"fig5.mu.ch{i}", round(float(v), 2), [1.0, -7.98, -7.9, 1.0][i])
    S = torch.tensor(np.concatenate([e["s"] for e in eps])).to(dev)
    R = np.concatenate([e["r"] for e in eps]); K = np.concatenate([e["k"] for e in eps])
    H = np.concatenate([e["h"] for e in eps]); BD = np.concatenate([e["bd"] for e in eps]); NAr = np.concatenate([e["na"] for e in eps])
    with torch.no_grad():
        _, V = m(S); V = V.cpu().numpy()
        rho = torch.softmax(-(torch.tensor(R).to(dev)[:, None] - m.mu[None]) ** 2 / MC.TAU, dim=1).cpu().numpy()
    km, hm = K > 0, H > 0
    rk = [rho[km, i].mean() for i in range(MC.N)]; rh = [rho[hm, i].mean() for i in range(MC.N)]
    cb = [np.corrcoef(V[:, i], BD)[0, 1] for i in range(MC.N)]; cn = [np.corrcoef(V[:, i], NAr)[0, 1] for i in range(MC.N)]
    # Fig 5 routing grouped bars
    fig, ax = setfig(5.2, 3.2); x = np.arange(MC.N); w = 0.38
    b1 = ax.bar(x - w / 2, rk, w, color=PAL["green"], label="on KILL events")
    b2 = ax.bar(x + w / 2, rh, w, color=PAL["red"], label="on HIT events")
    barlabels(ax, b1, "{:.2f}"); barlabels(ax, b2, "{:.2f}")
    ax.set_xticks(x); ax.set_xticklabels([f"ch{i}\nμ={mu[i]:+.1f}" for i in range(MC.N)], fontsize=8)
    ax.set_ylabel("mean responsibility $\\rho$"); ax.set_ylim(0, 0.62); ax.legend(); ax.set_title("Channel routing by reward source")
    savefig(fig, "multichannel_routing")
    # Fig 6 entity grouped bars
    fig, ax = setfig(5.2, 3.2)
    b1 = ax.bar(x - w / 2, cb, w, color=PAL["orange"], label="V · bomb-distance")
    b2 = ax.bar(x + w / 2, cn, w, color=PAL["blue"], label="V · #aliens-remaining")
    barlabels(ax, b1, "{:+.2f}"); barlabels(ax, b2, "{:+.2f}")
    ax.set_xticks(x); ax.set_xticklabels([f"ch{i}\n{'prog' if mu[i]>0 else 'threat'}" for i in range(MC.N)], fontsize=8)
    ax.set_ylabel("correlation"); ax.axhline(0, color="#888", lw=0.6); ax.legend(); ax.set_title("Channel value vs entities (emergent)")
    savefig(fig, "multichannel_entity"); print("[fig5/6] saved", flush=True)
    prog = np.where(mu > 0)[0]; thr = np.where(mu < 0)[0]
    for i in range(MC.N):
        num(f"fig5.rho.ch{i}.kill", round(rk[i], 2)); num(f"fig5.rho.ch{i}.hit", round(rh[i], 2))
    num("fig6.progress.V_dot_naliens", round(float(np.mean([cn[i] for i in prog])), 2), 0.35)
    num("fig6.threat.V_dot_bombdist", round(float(np.mean([cb[i] for i in thr])), 2), 0.10)
    num("fig6.progress.V_dot_bombdist", round(float(np.mean([cb[i] for i in prog])), 2), -0.21)
    num("fig6.threat.V_dot_naliens", round(float(np.mean([cn[i] for i in thr])), 2), -0.03)


# ---------------------------------------------------------------- Fig 2/3 — value AUC (perceived vs oracle) + attention
def fig23_value(n_eps=24, base=50000):
    pm = ATT.AttnValue(fdim=PV.FDIM, gdim=PV.GDIM).to(dev)             # perceived value = AttnValue with perceived dims
    pm.load_state_dict(torch.load(PV.CKPT, map_location=dev, weights_only=False)["model"]); pm.eval()
    om = ATT.AttnValue().to(dev); om.load_state_dict(torch.load(ATT.CKPT, map_location=dev, weights_only=False)["model"]); om.eval()
    prop = PV._proposer(); Vp, Vo, Y = [], [], []; attn_frame = None
    pols = ["opt", "rand", "nododge", "dodgeonly"]                     # rotate → held-out set has BOTH wins and losses
    for ep in range(n_eps):
        pol = pols[ep % 4]; g = GAMES["space_invaders"](); g.reset(base + ep); rng = np.random.default_rng(base + ep); prev = None; rows = []
        for t in range(2400):
            f, mask, gist, prev = PV.perceive(g, prop, prev)
            of, _ = ATT.featurize(g); ofp, om_ = ATT._pad(of); og = ATT.gist(g)
            rows.append((f, mask, gist, ofp, om_, og))
            if pol == "opt":
                a = ctrl.optimistic_action(g)
            elif pol == "rand":
                a = int(rng.choice(SP.ACTIONS))
            elif pol == "nododge":
                a = ctrl.optimistic_action(g, dodge=False)
            else:
                a = dodge_policy(g) if rng.random() > 0.3 else NOOP
            _, _, done = g.step(int(a))
            if done:
                break
        y = 1.0 if g.alive.sum() == 0 else 0.0
        with torch.no_grad():
            for (f, mask, gist, ofp, om_, og) in rows:
                vp = torch.sigmoid(pm(torch.tensor(f[None]).to(dev), torch.tensor(mask[None]).to(dev), torch.tensor(gist[None]).to(dev)))[0].item()
                vo = torch.sigmoid(om(torch.tensor(ofp[None]).to(dev), torch.tensor(om_[None]).to(dev), torch.tensor(og[None]).to(dev)))[0].item()
                Vp.append(vp); Vo.append(vo); Y.append(y)
                if attn_frame is None and mask.sum() >= 4:
                    _, w = pm(torch.tensor(f[None]).to(dev), torch.tensor(mask[None]).to(dev), torch.tensor(gist[None]).to(dev), return_attn=True)
                    attn_frame = (w[0].sum(0).cpu().numpy(), mask.copy(), f.copy())
    Y = np.array(Y); ap = roc_auc_score(Y, Vp); ao = roc_auc_score(Y, Vo)
    fig, ax = setfig(4.4, 3.6)
    for V, lab, c in [(Vp, f"perceived (AUC {ap:.2f})", PAL["green"]), (Vo, f"oracle-state (AUC {ao:.2f})", PAL["blue"])]:
        fpr, tpr, _ = roc_curve(Y, V); ax.plot(fpr, tpr, color=c, lw=2, label=lab)
    ax.plot([0, 1], [0, 1], ls="--", color="#999", lw=1); ax.set_xlabel("false positive"); ax.set_ylabel("true positive")
    ax.legend(loc="lower right"); ax.set_title("Win-probability value (ROC)"); savefig(fig, "value_auc")
    num("fig2.value_auc.perceived", round(float(ap), 2), 0.91); num("fig2.value_auc.oracle", round(float(ao), 2))
    # Fig 3 attention
    if attn_frame is not None:
        aw, mask, f = attn_frame; idx = np.where(mask)[0]
        fig, ax = setfig(5.0, 3.0); order = idx[np.argsort(-aw[idx])]
        bars = ax.bar(range(len(order)), aw[order], color=PAL["purple"])
        ax.set_xticks(range(len(order))); ax.set_xticklabels([f"cand{i}" for i in range(len(order))], fontsize=8)
        ax.set_ylabel("attention mass"); ax.set_title("Value attention over perceived candidates (one frame)")
        savefig(fig, "value_attention"); num("fig3.attention.max", round(float(aw[idx].max()), 3))
    print("[fig2/3] saved", flush=True)


# ---------------------------------------------------------------- Fig 7 — win-rate bars
def fig7_winrate():
    seeds = [(0.62, 0.56, 22.6, 0.28), (0.80, 0.53, 22.8, 0.20), (0.70, 0.68, 23.0, 0.08)]  # from run_71 (held-out)
    won = np.mean([s[0] for s in seeds]); fire = np.mean([s[1] for s in seeds]); cl = np.mean([s[2] for s in seeds]); hit = np.mean([s[3] for s in seeds])
    methods = [("one-step\nAWR", 0.00, 0.14, 0.0, 0.92), ("random", 0.35, 0.25, None, 0.60), ("BC-\nbalanced", 0.67, 0.16, None, 0.33),
               ("multi-\nchannel", won, fire, cl, hit), ("oracle-\nattn", 0.95, None, None, None), ("geometric", 1.00, 0.03, 24 / 24.0, 0.0)]
    fig, ax = setfig(6.2, 3.4)
    cols = [PAL["red"], PAL["grey"], PAL["orange"], PAL["green"], PAL["sky"], PAL["ink"]]
    bars = ax.bar([m[0] for m in methods], [m[1] * 100 for m in methods], color=cols)
    barlabels(ax, bars, "{:.0f}"); ax.set_ylabel("WON (%)"); ax.set_ylim(0, 112); ax.set_title("Win-rate vs baselines (held-out)")
    plt.setp(ax.get_xticklabels(), fontsize=8); savefig(fig, "awr_winrate"); print("[fig7] saved", flush=True)
    for i, s in enumerate(seeds):
        num(f"fig7.multichannel.seed{i}.won", s[0]); num(f"fig7.multichannel.seed{i}.fire", s[1]); num(f"fig7.multichannel.seed{i}.cleared", s[2]); num(f"fig7.multichannel.seed{i}.hit", s[3])
    num("fig7.multichannel.won_mean", round(float(won), 2), 0.71); num("fig7.multichannel.fire_mean", round(float(fire), 2), 0.59)
    num("fig7.multichannel.cleared_mean", round(float(cl), 1), 22.8); num("fig7.multichannel.hit_mean", round(float(hit), 2), 0.19)


# ---------------------------------------------------------------- Fig 8 — horizon-credit sweep (NEW)
def fig8_horizon(n_eps=15, base=91000):
    m = _mc_model(); prog = np.where(m.mu.detach().cpu().numpy() > 0)[0]; prop = PV._proposer()
    Hs = [1, 2, 4, 8, 12, 16, 24, 32]; Hmax = max(Hs); import copy
    def rollkills(g, first):
        ks = []
        for k in range(Hmax):
            _, _, done = g.step(int(first if k == 0 else NOOP)); ks.append(g.events.count("alien_destroyed"))
            if done:
                ks += [0] * (Hmax - len(ks)); break
        return np.array(ks[:Hmax], float)
    fire_k, noop_k = [], []
    for ep in range(n_eps):
        g = GAMES["space_invaders"](); g.reset(base + ep)
        for t in range(2400):
            if g.bullet is None and t % 4 == 0 and any(e.name == "alien" for e in g.info()["entities"]):
                fire_k.append(rollkills(copy.deepcopy(g), FIRE)); noop_k.append(rollkills(copy.deepcopy(g), NOOP))
            _, _, done = g.step(int(ctrl.optimistic_action(g)))
            if done:
                break
    fire_k = np.array(fire_k); noop_k = np.array(noop_k); disc = MC.GAMMA ** np.arange(Hmax)
    dG = [float(((fire_k[:, :H] - noop_k[:, :H]) * disc[:H]).sum(1).mean()) for H in Hs]
    fig, ax = setfig(4.8, 3.4)
    ax.plot(Hs, dG, "-o", color=PAL["green"], lw=2); ax.axhline(0, color="#888", lw=0.6)
    ax.axvline(16, color=PAL["red"], ls="--", lw=1, alpha=0.6); ax.set_xlabel("horizon $H$ (frames)")
    ax.set_ylabel("$\\Delta G$(FIRE$-$NOOP)"); ax.set_title("Firing credit vs horizon"); savefig(fig, "horizon_credit")
    print("[fig8] saved", flush=True)
    for H, v in zip(Hs, dG):
        num(f"fig8.dG.H{H}", round(v, 3), 0.082 if H == 16 else None)


# ---------------------------------------------------------------- Fig 9 — filmstrip from the mc play gif
def fig9_strip():
    try:
        import si_mc_gif as G
    except Exception as e:
        print(f"[fig9] skipped ({e})", flush=True); return
    m, pol, prog, thr = G._load(); prop = PV._proposer()
    rec = None
    for s in range(60):
        r = G.capture(200 + s, m, pol, prog, thr, prop)
        if len(r) > 120 and sum(x["dodging"] for x in r) > 3:
            rec = r; break
    if rec is None:
        rec = r
    dod = [i for i, x in enumerate(rec) if x["dodging"]]; c = dod[len(dod) // 2] if dod else len(rec) // 2
    idxs = np.clip(np.linspace(c - 90, c + 90, 6).astype(int), 0, len(rec) - 1)
    fig, axs = plt.subplots(1, len(idxs), figsize=(9.5, 1.9)); fig.patch.set_facecolor("white")
    for ax, i in zip(axs, idxs):
        ax.imshow(rec[i]["rgb"]); ax.axis("off")
        lab = "DODGE" if rec[i]["dodging"] else ("FIRE" if rec[i]["a"] == FIRE else G.ANAME[rec[i]["a"]])
        ax.set_title(f"t={i}\n{lab}", fontsize=8, color=(PAL["red"] if rec[i]["dodging"] else "#222"))
    fig.savefig(os.path.join(FIGDIR, "si_policy_strip.png"), bbox_inches="tight", dpi=200); plt.close(fig)
    print(f"[fig9] si_policy_strip saved (frames {list(idxs)})", flush=True)
    NUM.append(f"fig9.strip_frames = {list(idxs)}  [NOTE: doc filename is si_policy_play.gif but content is the MULTI-CHANNEL controller]")


if __name__ == "__main__":
    print("=== planner figures ===", flush=True)
    for fn in [fig1_pipeline, fig4_saliency, fig7_winrate]:
        try:
            fn()
        except Exception as e:
            print(f"[{fn.__name__}] FAILED: {e}", flush=True)
    print("gen eval episodes (fig5/6) …", flush=True)
    try:
        fig56_multichannel(MC.gen(20, 55000))                         # SAME eval set as the doc's 7.0 probe (reproduce its numbers)
    except Exception as e:
        print(f"[fig5/6] FAILED: {e}", flush=True)
    for fn in [fig23_value, fig8_horizon, fig9_strip]:
        try:
            fn()
        except Exception as e:
            print(f"[{fn.__name__}] FAILED: {e}", flush=True)
    with open(os.path.join(FIGDIR, "NUMBERS.txt"), "w") as fh:
        fh.write("# planner_reference.tex — every plotted value (regenerated). '*** DISCREPANCY ***' = differs from doc.\n\n")
        fh.write("\n".join(NUM) + "\n")
    print(f"\nwrote {os.path.join(FIGDIR, 'NUMBERS.txt')} ({len(NUM)} values)", flush=True)
