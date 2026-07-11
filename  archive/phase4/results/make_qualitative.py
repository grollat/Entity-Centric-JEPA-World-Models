"""
Qualitative figures that need model inference: M1 opponent-channel decomposition of a REAL frame, proposer
detection overlays (all 3 games), and the ε predictive-residual energy map. Reuses phase0 infra.

    python make_qualitative.py
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "phase0"))
sys.path.insert(0, os.path.join(ROOT, "phase1")); sys.path.insert(0, os.path.join(ROOT, "phase2"))
import matplotlib.pyplot as plt
from plotstyle import setfig, savefig, PAL
from sim import GAMES, Renderer
from softcolor import render_soft
from m1_opponency import opponent, magno, parvo_chroma_motion
from proposer import Proposer
from train_proposer import _chan, ACTS
from gate1 import dev


def _frames(game, seed=77, n=6):
    g = GAMES[game](); g.reset(seed); rng = np.random.default_rng(seed); acts = ACTS[game]
    rgb = []
    for t in range(n):
        rgb.append(render_soft(g, Renderer)); g.step(int(rng.choice(acts)))
    return np.array(rgb)                                                  # (n,84,84,3) uint8


# ---------- A1 opponency: real-frame M1 decomposition ----------
def a1_opponency():
    rgb = _frames("combat", n=4)
    opp = opponent(rgb[-1].astype(np.float32))                            # (84,84,3) [L,RG,BY]
    mag = magno(rgb.astype(np.float32))[-1]                               # (84,84) luminance motion (last pair)
    par = parvo_chroma_motion(rgb.astype(np.float32))[-1]                 # (84,84) chroma motion (last pair)
    fig, ax = setfig(8.4, 3.0, n=5)
    panels = [(rgb[-1], "soft-colour frame", None), (opp[..., 0], "L (luminance)", "gray"),
              (opp[..., 1], "RG (red–green)", "RdGy_r"), (mag, "magno = |ΔL| (motion)", "magma"),
              (par, "parvo (chroma motion)", "viridis")]
    for a, (im, ttl, cm) in zip(ax, panels):
        a.imshow(im if cm else im, cmap=cm); a.set_title(ttl, fontsize=9.5); a.axis("off")
    fig.suptitle("M1 opponent channels on a real frame — magno (motion) is colour-blind; parvo carries chroma", fontsize=11, fontweight="bold")
    return savefig(fig, "A1_opponency")


# ---------- A2 detection overlays ----------
def a2_overlay():
    prop = Proposer(K=8, C=128, in_ch=4).to(dev)
    prop.load_state_dict(torch.load(os.path.join(ROOT, "phase0", "proposer.pt"), map_location=dev)["model"]); prop.eval()
    games = ["combat", "pong", "breakout"]
    fig, ax = setfig(7.8, 2.9, n=3)
    for a, game in zip(ax, games):
        rgb = _frames(game, n=4); Lprev = None; chans = []
        for t in range(len(rgb)):
            ch, Lprev = _chan(rgb[t], Lprev); chans.append(ch)
        with torch.no_grad():
            kp, pres, e, _ = prop.detect(torch.from_numpy(np.array(chans, np.float32)).to(dev))
        kpn = kp[-1].cpu().numpy(); pn = pres[-1].cpu().numpy()
        a.imshow(rgb[-1]); a.axis("off"); a.set_title(game, fontsize=10)
        for k in range(len(kpn)):
            if pn[k] > 0.5:
                x = (kpn[k, 0] + 1) / 2 * 84; y = (kpn[k, 1] + 1) / 2 * 84
                a.scatter([x], [y], s=90, facecolors="none", edgecolors=PAL["yellow"], linewidths=2.0)
                a.scatter([x], [y], s=10, c=PAL["red"])
    fig.suptitle("Proposer detections (presence>0.5) overlaid — structured keypoints land on entities", fontsize=11, fontweight="bold")
    return savefig(fig, "A2_overlay")


# ---------- A5 ε predictive-residual energy map ----------
def a5_energy():
    import stage_p0 as sp
    from scipy.ndimage import zoom
    m = sp._model(dev); m.load_state_dict(torch.load(sp.CKPT, map_location=dev)["model"]); m.eval()
    data = sp._collect(m, n_eps=6, base=50000)
    Ztr = np.concatenate([d["Z"] for d in data[:-1]]); Ftr = np.concatenate([d["F1"] for d in data[:-1]])
    gmod = sp._fit_g(Ztr, Ftr, Ftr.shape[1], Ftr.shape[-1]); gmod.eval()
    d = data[-1]; mv = d["MOV"].reshape(len(d["MOV"]), -1).sum(1); t = int(np.argmax(mv[2:]) + 2)
    with torch.no_grad():
        Z = torch.from_numpy(d["Z"]).float().to(dev); Phi = torch.from_numpy(d["F1"]).float().to(dev)
        win = torch.stack([Z[t - 2], Z[t - 1]], 0)[None]
        zhat = Z[t - 1] + m.predictor(win, torch.tensor([int(d["a"][t - 1])]).to(dev), present=None)[0]
        recon = gmod(zhat[None])[0]
        eps = (Phi[t] - recon[0]).cpu().numpy(); phi = Phi[t].cpu().numpy()
    em = sp._energy_map(torch.from_numpy(eps)).numpy(); pm = sp._energy_map(torch.from_numpy(phi)).numpy()
    mov = d["MOV"][t]
    up = lambda a: zoom(a, 84 / a.shape[-1], order=1)
    fig, ax = setfig(7.8, 2.9, n=3)
    for a, im, ttl, cm in [(ax[0], up(pm), "Φ energy (raw features)\ndiffuse", "magma"),
                           (ax[1], up(em), "ε = Φ − g(ẑ) energy\nconcentrated on movers/collisions", "magma"),
                           (ax[2], up(mov.astype(float)), "ground-truth movers", "Greens")]:
        a.imshow(im, cmap=cm); a.set_title(ttl, fontsize=9.5); a.axis("off")
    fig.suptitle("Predictive-coding residual ε: surprise lights up movers, cancels the static scene", fontsize=11, fontweight="bold")
    return savefig(fig, "A5_energy")


# ---------- A4 slot-tracking filmstrip through a crossing ----------
def a4_filmstrip():
    from associator import Associator
    import portability.combat_episodes as ce
    from sim.combat import CombatCore, CombatConfig
    prop = Proposer(K=8, C=128, in_ch=4).to(dev); prop.load_state_dict(torch.load(os.path.join(ROOT, "phase0", "proposer.pt"), map_location=dev)["model"]); prop.eval()
    assoc = Associator(K=8, e_dim=16).to(dev); assoc.load_state_dict(torch.load(os.path.join(ROOT, "phase0", "associator.pt"), map_location=dev)["model"]); assoc.eval()
    W, H = 200.0, 240.0
    for seed in range(83000, 83040):
        f, tanks, head, a, _ = ce.episode(seed, decorrelate=True)
        dist = np.hypot(tanks[:, 0, 0] - tanks[:, 1, 0], tanks[:, 0, 1] - tanks[:, 1, 1])
        tc = int(np.argmin(dist))
        if dist[tc] > 14 or tc < 6 or tc > len(a) - 6:
            continue
        g = CombatCore(CombatConfig(opp_independent=True)); g.reset(seed); soft = []; rgb = []; Lprev = None
        for t in range(len(a)):
            im = render_soft(g, Renderer); rgb.append(im); ch, Lprev = _chan(im, Lprev); soft.append(ch); g.step(int(a[t]))
        with torch.no_grad():
            kp, pres, e, _ = prop.detect(torch.from_numpy(np.array(soft, np.float32)).to(dev))
            slots = assoc.init_slots(kp[0:1], e[0:1]); track = [slots["pos"][0].cpu().numpy()]
            for t in range(1, len(kp)):
                _, slots = assoc.step(slots, kp[t:t + 1], e[t:t + 1], hard=True); track.append(slots["pos"][0].cpu().numpy())
        track = np.array(track)
        sp0 = (track[tc - 4] + 1) / 2 * np.array([W, H])
        sid = [int(np.argmin(np.hypot(sp0[:, 0] - tanks[tc - 4, e2, 0], sp0[:, 1] - tanks[tc - 4, e2, 1]))) for e2 in range(2)]
        cols = [PAL["red"], PAL["sky"]]
        ts = [tc - 4, tc - 2, tc, tc + 2, tc + 4]
        fig, ax = setfig(9.5, 2.4, n=5)
        for a_, t in zip(ax, ts):
            a_.imshow(rgb[t]); a_.axis("off"); a_.set_title(f"t={t-tc:+d}" + ("  (crossing)" if t == tc else ""), fontsize=9)
            sp = (track[t] + 1) / 2 * np.array([84 / W, 84 / H]) * np.array([W, H]) / np.array([W, H]) * 84
            sp = (track[t] + 1) / 2 * 84
            for k, c in zip(sid, cols):
                a_.scatter([sp[k, 0]], [sp[k, 1]], s=130, facecolors="none", edgecolors=c, linewidths=2.6)
        fig.suptitle("Slot-tracking through a tank crossing — learned re-id preserves identity (no swap)", fontsize=11, fontweight="bold")
        return savefig(fig, "A4_filmstrip")
    raise RuntimeError("no clean crossing found in seed range")


if __name__ == "__main__":
    for fn in (a1_opponency, a2_overlay, a5_energy, a4_filmstrip):
        try:
            print("  ✓", fn())
        except Exception as ex:
            import traceback; traceback.print_exc(); print("  ✗", fn.__name__, ex)
