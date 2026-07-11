"""
Per-slot world-model inspection GIF. For a game (default pong) and a few seeds, bind every frame into slot latents,
fit a latent→pixel readout, then at each frame roll the relational predictor ROLL steps under the ACTUAL action and
decode EVERY slot's predicted trajectory. Overlays, per slot (colour-coded):
  • current perceived detection (filled dot, the position the binder is seeded at)
  • the world-model ROLLOUT prediction (dotted, ROLL steps ahead)   ← what we want to inspect
  • the ACTUAL future trajectory (thin solid, faint)                ← ground truth to compare against
  • the constant-velocity (CV) endpoint (×)                         ← the baseline the BFO gate compares to
The right panel plots per-slot rollout endpoint ERROR (px) — model (solid) vs CV (dashed) — over the episode, with
the current frame marked; the title shows the per-slot 1-step LATENT prediction error (align, σ-normalized).

    PYTORCH_ENABLE_MPS_FALLBACK=1 ../.venv/bin/python inspect_slots_gif.py [game] [seed0 seed1 ...]
Writes src/inspect/<game>_slots_<seed>.gif.
"""
from __future__ import annotations
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "simulator"))
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from sklearn.linear_model import Ridge
import config as C
from world_model import world_model as WM
WM.UNIFIED = True                                                # this rebuild ships only the unified cross-game model
import world_model_eval as EV
from games import GAMES
from core.render import Renderer
from utils.softcolor import render_soft
from utils.m1 import chan as _chan
from utils.device import get_device

dev = get_device()
ROLL, STRIDE, STACK = 5, WM.STRIDE, WM.STACK
ORACLE = False                                                   # set from CLI; True → oracle role_slots seed + wm_<game>_oracle.pt


def _episode(game, seed, max_steps=600):
    """Collect one episode's (M1, seed positions, presence, actions, orientation). Perceived seed by default; when
    ORACLE, the seed is the oracle `config.role_slots` (reads g.info) + the model is the oracle checkpoint — so the
    two GIFs isolate whether a slot's prediction failure is the SEED or the PREDICTOR.
    game : str — game name.  seed : int — episode/sim seed (random data-gen actions).  max_steps : int — episode cap.
    returns: (M1 (T,4,84,84), POS (T,ns,2)[-1,1], PRES (T,ns), ACT (T,), ORI (T,ns,2)) — same tuple as WM.episode."""
    if not ORACLE:
        return WM.episode(game, seed, max_steps)[:5]   # drop the birth loss-mask (viz doesn't need it)
    g = GAMES[game](); g.reset(seed); rng = np.random.default_rng(seed); ns = C.NS[game]
    acts = C.ACTIONS[game]; a2i = {a: i for i, a in enumerate(acts)}
    M1, POS, PRES, ACT = [], [], [], []; Lprev = None
    for t in range(max_steps):
        ch, Lprev = _chan(render_soft(g, Renderer), Lprev); M1.append(ch.astype(np.float16))
        posn, pres = C.role_slots(g.info(), ns, game); POS.append(posn); PRES.append(pres)
        a = int(rng.choice(acts)); ACT.append(a2i[a]); _, _, done = g.step(a)
        if done:
            break
    M1 = np.array(M1, np.float16); POS = np.array(POS, np.float32); PRES = np.array(PRES, np.float32); ACT = np.array(ACT, np.int64)
    ORI = np.array([WM._ori_read(np.asarray(M1[t, 0], np.float32), POS[t]) for t in range(len(M1))], np.float16)
    return M1, POS, PRES, ACT, ORI


def _load_model(game):
    """Load the world model — perceived checkpoint `wm_<game>.pt`, or `wm_<game>_oracle.pt` when ORACLE."""
    m = WM._model(game, dev)
    ck = WM.CKPT(game) if not ORACLE else os.path.join(os.path.dirname(WM.CKPT(game)), f"wm_{game}_oracle.pt")
    m.load_state_dict(torch.load(ck, map_location=dev)["model"]); m.eval(); return m
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"); os.makedirs(OUT, exist_ok=True)  # gifs → full_architecture/results
# per-game slot role names (effector = slot 0), for the legend — from config._ROLES; falls back to slot indices
ROLE_NAMES = {"pong": ["paddle", "ball", "opponent"], "breakout": ["paddle", "ball"],
              "combat": ["tank", "opponent", "shell", "shell", "shell"],
              "space_invaders": ["ship", "bomb", "bullet"], "pacman": ["pacman", "ghost", "ghost", "ghost", "ghost"]}
SLOT_COLORS = ["#7CFC00", "#00E5FF", "#FF3DDB", "#FFB300", "#FF5252"]   # effector, then movers


def _readout(m, game, seeds):
    """Fit ONE Ridge latent→perceived-px readout, pooling all present slots over `seeds` episodes.
    m     : EntityJEPA — loaded world model.
    game  : str — game name.
    seeds : list[int] — episode seeds used to fit the readout.
    returns: (Ridge, dict) — the fitted readout, and {} (placeholder). Decodes any slot latent to px in [0,84]."""
    X, Y = [], []
    for sd in seeds:
        f, pos, pres, a, ori = _episode(game, sd)
        Z = EV._bind_episode(game, m, f, pos, pres, ori); px = EV._px(pos)
        for t in range(STACK, len(f)):
            for s in range(C.NS[game]):
                if pres[t, s] > 0.5:
                    X.append(Z[t, s]); Y.append(px[t, s])
    return Ridge(10.0).fit(np.array(X), np.array(Y))


@torch.no_grad()
def episode_rollouts(m, game, seed, readout):
    """Play one RANDOM-action episode; per frame roll every slot ROLL steps and decode. Returns everything the GIF needs.
    m       : EntityJEPA — loaded world model.
    game    : str — game name.
    seed    : int — episode seed (random data-gen actions, so the dynamics are real game motion).
    readout : Ridge — latent→px decoder from `_readout`.
    returns: dict with frames (list of RGB), and per-frame: det (ns,2 px + presence), pred (ns,ROLL,2 model px traj),
             fut (ns,ROLL,2 actual future px), cv (ns,2 CV endpoint px), align (ns, 1-step σ-norm latent err)."""
    ns = C.NS[game]
    f, pos, pres, a, ori = _episode(game, seed)
    Z = EV._bind_episode(game, m, f, pos, pres, ori); px = EV._px(pos)
    # σ per latent dim (for the align metric), from consecutive bound latents (same as the training align normaliser)
    zt = torch.from_numpy(Z).float()
    sig = (zt[STACK + 1:] - zt[STACK:-1]).reshape(-1, Z.shape[-1]).std(0).clamp_min(1e-3).numpy()
    T = len(f); rec = dict(frames=[], det=[], pred=[], fut=[], cv=[], align=[])
    # replay the SAME (seed, actions) deterministically to capture RGB frames aligned with the recorded latents
    gr = GAMES[game](); gr.reset(seed); Rr = Renderer(gr, 240, 240, grayscale=False); RGB = []
    for t in range(T):
        RGB.append(Rr.render())
        if t < len(a):
            gr.step(int(a[t]))                                    # a[t] is the GLOBAL action VALUE (0-5), not a local index
    for t in range(STACK + STRIDE, T - ROLL * STRIDE, 1):
        win = [torch.from_numpy(Z[t - STRIDE][None]).float().to(dev), torch.from_numpy(Z[t][None]).float().to(dev)]
        prm = torch.from_numpy(pres[t][None]).float().to(dev)
        pred = np.zeros((ns, ROLL, 2), np.float32)
        z_after1 = None
        for i in range(ROLL):
            ai = torch.tensor([int(a[min(t + i * STRIDE, len(a) - 1)])]).to(dev)
            out = m.predictor(torch.stack(win, 1), ai, present=prm); zn = win[-1] + out
            if i == 0:
                z_after1 = zn[0].cpu().numpy()
            pred[:, i] = readout.predict(zn[0].cpu().numpy())
            win = [win[1], zn]
        fut = np.stack([px[min(t + (i + 1) * STRIDE, T - 1)] for i in range(ROLL)], 1)   # (ns,ROLL,2) actual future
        vel = px[t] - px[t - STRIDE]; cv = px[t] + vel * ROLL                            # (ns,2) CV endpoint
        align = np.sqrt((((z_after1 - Z[t + STRIDE]) / sig) ** 2).mean(-1))              # (ns,) 1-step latent err
        rec["frames"].append(RGB[t]); rec["det"].append(np.concatenate([px[t], pres[t][:, None]], 1))
        rec["pred"].append(pred); rec["fut"].append(fut); rec["cv"].append(cv); rec["align"].append(align)
    return rec


def make(game, seed):
    """Build and save the per-slot inspection GIF for one (game, seed)."""
    m = _load_model(game); ns = C.NS[game]
    ro = _readout(m, game, [41000, 41001, 41002, 41003])            # readout fit on held-out episodes (disjoint from the GIF seed)
    rec = episode_rollouts(m, game, seed, ro)
    _rn = ROLE_NAMES.get(game, []); names = [_rn[i] if i < len(_rn) else f"m{i}" for i in range(ns)]; SC = 240 / 84
    # per-slot rollout endpoint error over the episode (model vs CV), for the right panel
    Ferr = np.array([[np.hypot(*(rec["pred"][fi][s, -1] - rec["fut"][fi][s, -1])) if rec["det"][fi][s, 2] > 0.5 else np.nan
                      for s in range(ns)] for fi in range(len(rec["frames"]))])
    Cerr = np.array([[np.hypot(*(rec["cv"][fi][s] - rec["fut"][fi][s, -1])) if rec["det"][fi][s, 2] > 0.5 else np.nan
                      for s in range(ns)] for fi in range(len(rec["frames"]))])
    fig, (axg, axe) = plt.subplots(1, 2, figsize=(9, 4.2), gridspec_kw={"width_ratios": [1, 1]}); fig.patch.set_facecolor("#0b0e14")
    axg.axis("off"); im = axg.imshow(rec["frames"][0])
    dots, preds, futs, cvs = [], [], [], []
    for s in range(ns):
        c = SLOT_COLORS[s % len(SLOT_COLORS)]
        dots.append(axg.scatter([], [], s=90, marker="*" if s == 0 else "o", color=c, edgecolors="k", lw=0.6, zorder=5, label=names[s] if s < len(names) else f"slot{s}"))
        preds.append(axg.plot([], [], ":", color=c, lw=1.8, zorder=4)[0])
        futs.append(axg.plot([], [], "-", color=c, lw=1.0, alpha=0.35, zorder=3)[0])
        cvs.append(axg.scatter([], [], s=55, marker="x", color=c, lw=1.4, zorder=4))
    axg.legend(loc="upper right", fontsize=7, facecolor="#12151c", labelcolor="#ddd", framealpha=0.7)
    axe.set_facecolor("#12151c"); axe.set_xlim(0, len(rec["frames"]))
    # cap the y-axis to the MODEL error range so the model line is readable; CV spikes (bounces) clip off the top
    mfin = Ferr[np.isfinite(Ferr)]; cap = (np.percentile(mfin, 98) * 1.4 + 8) if mfin.size else 100.0
    axe.set_ylim(0, cap); axe.set_xlabel("frame", color="#aaa", fontsize=8)
    axe.set_ylabel("rollout endpoint error (px)", color="#aaa", fontsize=8); axe.tick_params(colors="#888", labelsize=7)
    elines, clines = [], []
    for s in range(ns):
        c = SLOT_COLORS[s % len(SLOT_COLORS)]
        elines.append(axe.plot([], [], "-", color=c, lw=1.6, label=f"{names[s]} model")[0])
        clines.append(axe.plot([], [], "--", color=c, lw=1.0, alpha=0.6)[0])
    (vmark,) = axe.plot([], [], color="#ffffff", lw=0.8, ls=":")
    axe.legend(loc="upper left", fontsize=6.5, facecolor="#12151c", labelcolor="#ddd", framealpha=0.7, title="solid=WM · dashed=CV (spikes clip)", title_fontsize=6.5)
    ttl = fig.suptitle("", color="#eee", fontsize=10)

    def upd(i):
        im.set_data(rec["frames"][i]); det = rec["det"][i]; al = rec["align"][i]
        parts = []
        for s in range(ns):
            present = det[s, 2] > 0.5
            dots[s].set_offsets([[det[s, 0] * SC, det[s, 1] * SC]] if present else np.empty((0, 2)))
            if present:
                pr = rec["pred"][i][s]; ft = rec["fut"][i][s]
                preds[s].set_data(np.r_[det[s, 0], pr[:, 0]] * SC, np.r_[det[s, 1], pr[:, 1]] * SC)
                futs[s].set_data(np.r_[det[s, 0], ft[:, 0]] * SC, np.r_[det[s, 1], ft[:, 1]] * SC)
                cvs[s].set_offsets([[rec["cv"][i][s, 0] * SC, rec["cv"][i][s, 1] * SC]])
                parts.append(f"{(ROLE_NAMES.get(game,['']*ns)[s] if s<len(ROLE_NAMES.get(game,[])) else str(s))} {al[s]:.2f}")
            else:
                preds[s].set_data([], []); futs[s].set_data([], []); cvs[s].set_offsets(np.empty((0, 2)))
        for s in range(ns):
            elines[s].set_data(range(i + 1), Ferr[:i + 1, s]); clines[s].set_data(range(i + 1), Cerr[:i + 1, s])
        vmark.set_data([i, i], axe.get_ylim())
        ttl.set_text(f"{game} seed {seed} — per-slot WM rollout (dotted) vs actual (faint) vs CV (×)   |   1-step latent align: " + "  ".join(parts))
        return [im, *dots, *preds, *futs, *cvs, *elines, *clines, vmark]

    anim = animation.FuncAnimation(fig, upd, frames=len(rec["frames"]), interval=110)
    path = os.path.join(OUT, f"{game}_slots_{'oracle_' if ORACLE else ''}{seed}.gif")
    anim.save(path, writer=animation.PillowWriter(fps=10)); plt.close(fig)
    print(f"wrote {path} ({len(rec['frames'])} frames)", flush=True)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:]]
    ORACLE = "oracle" in args; args = [a for a in args if a != "oracle"]      # `oracle` flag anywhere in argv
    game = args[0] if args and not args[0].isdigit() else "pong"
    seeds = [int(s) for s in args if s.isdigit()] or [92000, 92001]
    print(f"game={game} oracle={ORACLE} seeds={seeds}", flush=True)
    for sd in seeds:
        make(game, sd)
    print("DONE", flush=True)
