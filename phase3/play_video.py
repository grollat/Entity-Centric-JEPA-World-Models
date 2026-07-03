"""
Shareable showcase video: ONE varied WINNING game played by the LEARNED policy, with
  • the world-model's extracted SLOTS marked (all 4 entities decoded from the latent → demonstrates localization),
  • a world-model ROLLOUT of the predicted shell trajectory while a shell is airborne (visual only — not used by π),
  • the live win-probability V(s).
No predicted-enemy-path line. Output: results/combat_showcase.mp4

    python play_video.py
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_P1 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase1")
_P2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2")
_P0 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase0")
sys.path.insert(0, _P1); sys.path.insert(0, _P2); sys.path.insert(0, _P0)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from sklearn.linear_model import Ridge
from sim import Renderer
from sim.combat import CombatCore, CombatConfig
from sim.core import NOOP, FIRE, UP, DOWN, LEFT, RIGHT
from softcolor import render_soft
from portability.combat_vc_ori import _model as combat_model, CKPT as COMBAT_CKPT
from gate1 import dev
from value_model import VHead, make_states, K, _stack, STACK, STRIDE
import combat_value as cv
from heading_fix import hv, gen_head_dataset, HEAD_CKPT
from stage2_policy import Policy, _state as pol_state, POL_CKPT, ACTS
import imageio_ffmpeg
matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()   # matplotlib uses its own path
W, H = 200.0, 240.0; RES = 168; HZ = 9
ANAME = {NOOP: "HOLD", FIRE: "FIRE", UP: "FWD", DOWN: "REV", LEFT: "LEFT", RIGHT: "RIGHT"}
OUT = os.path.join(_P0, "..", "results", "combat_showcase.mp4")


@torch.no_grad()
def shell_rollout(m, R, zprev, zc, pres):
    """roll the world model forward under HOLD, decode the my-shell slot (idx 2) → predicted trajectory (px)."""
    pr = torch.from_numpy(pres[None]).float().to(dev); hist = [torch.from_numpy(zprev).float().to(dev), torch.from_numpy(zc).float().to(dev)]
    path = []
    for k in range(HZ):
        hist.append(hist[-1] + m.predictor(torch.stack(hist[-2:], 0)[None], torch.tensor([NOOP]).to(dev), present=pr)[0])
        path.append(R.predict(hist[-1][:4].cpu().numpy())[2])
    return np.clip(np.array(path), [0, 0], [W, H])


@torch.no_grad()
def replay(m, V, pi, R, seed, to=1, max_steps=300):
    g = CombatCore(CombatConfig(opp_fire_every=18, opp_fire_cone=0.25)); g.reset(seed)
    soft = []; grays = []; Z7 = []; heads = []; acts = []; slotpx = []; spres = []; shellp = []; sc = []; zprev = None; prev_a = NOOP
    for t in range(max_steps):
        sfull = render_soft(g, Renderer, h=RES, w=RES); grays.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0)
        posn, pres = cv._slots(g); a = NOOP
        if len(grays) > STACK:
            zc = m.bind_cond(torch.from_numpy(_stack(grays, len(grays) - 1)).float()[None].to(dev),
                             torch.from_numpy(posn[None]).float().to(dev), present=torch.from_numpy(pres[None]).float().to(dev))[0].cpu().numpy()
            a = ACTS[int(pi(torch.from_numpy(pol_state(zc, g, prev_a))[None].to(dev)).argmax(-1).item())]
            slotpx.append(np.clip(R.predict(zc[:4]), [0, 0], [W, H]))   # all 4 slots decoded from the latent
            spres.append(pres[:4].copy())
            shellp.append(shell_rollout(m, R, zprev, zc, pres) if (pres[2] > 0.5 and zprev is not None) else None)
            Z7.append(zc); heads.append(hv(g.pth, g.eth)); acts.append(a); soft.append(sfull); sc.append((g.score_me, g.score_opp)); zprev = zc
        prev_a = a; g.step(int(a))
        if max(g.score_me, g.score_opp) >= to:
            break
    if len(Z7) < 12:
        return None
    Z7 = np.array(Z7, np.float32); rawh = np.concatenate([Z7[:, :4].reshape(len(Z7), -1), np.array(heads, np.float32)], 1)
    Vseq = torch.sigmoid(V(torch.from_numpy(make_states({"Z": rawh})).to(dev))).cpu().numpy()
    off = K - 1; sd = np.array([a - b for a, b in sc])
    hits = [(i - off, int(np.sign(sd[i] - sd[i - 1]))) for i in range(1, len(sd)) if sd[i] != sd[i - 1] and i - off >= 0]
    A = np.array(acts[off:off + len(Vseq)])
    variety = (np.sum(A == FIRE) >= 1) + (np.sum((A == LEFT) | (A == RIGHT)) >= 4) + (np.sum(A == UP) >= 4)
    moves = int(np.sum((A == LEFT) | (A == RIGHT) | (A == UP) | (A == DOWN)))   # maneuvering (turns+drives)
    return dict(soft=soft[off:off + len(Vseq)], V=Vseq, acts=acts[off:off + len(Vseq)], slotpx=slotpx[off:off + len(Vseq)],
                spres=spres[off:off + len(Vseq)], shellp=shellp[off:off + len(Vseq)], hits=hits,
                Y=int(g.score_me > g.score_opp), score=(g.score_me, g.score_opp), variety=int(variety), nfire=int(np.sum(A == FIRE)), moves=moves)


def build(gm, fps=14):
    sx, sy = RES / W, RES / H
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(9.0, 4.3), gridspec_kw={"width_ratios": [1, 1.05]})
    SC = [("player", "#2ca02c", "o"), ("enemy", "#1f77b4", "o"), ("my shell", "#F0E442", "D"), ("enemy shell", "#D55E00", "D")]

    def draw(fi):
        axL.clear(); axR.clear(); axL.imshow(gm["soft"][fi]); axL.axis("off")
        sp = gm["slotpx"][fi]; pr = gm["spres"][fi]
        for k, (nm, col, mk) in enumerate(SC):
            if pr[k] > 0.5:
                axL.scatter([sp[k, 0] * sx], [sp[k, 1] * sy], s=130 if k < 2 else 80, facecolors="none", edgecolors=col, marker=mk, linewidths=2.2)
        if gm["shellp"][fi] is not None:                               # world-model rollout of the fired shell
            pa = gm["shellp"][fi]; axL.plot(pa[:, 0] * sx, pa[:, 1] * sy, ":", color="#F0E442", lw=2.0, alpha=0.95)
            axL.scatter([pa[-1, 0] * sx], [pa[-1, 1] * sy], s=40, color="#F0E442", marker="x")
        axL.text(0.03, 0.04, f"model action: {ANAME[gm['acts'][fi]]}", transform=axL.transAxes, fontsize=11, fontweight="bold",
                 color="w", bbox=dict(boxstyle="round", fc="#222", ec="none", alpha=0.75))
        axL.set_title("Learned policy plays (reactive, no rollout) — final {}–{} WIN\n"
                      "○ = world-model slots (all entities localized)   ⋯ = predicted shell rollout".format(*gm["score"]), fontsize=8.5)
        v = gm["V"][:fi + 1]; x = np.arange(len(v))
        axR.plot(x, v, color="#0072B2", lw=2.2)
        axR.fill_between(x, 0.5, v, where=(v >= 0.5), color="#0072B2", alpha=0.18)
        axR.fill_between(x, 0.5, v, where=(v < 0.5), color="#D55E00", alpha=0.18)
        axR.axhline(0.5, color="#999", ls="--", lw=1); axR.scatter([fi], [gm["V"][fi]], s=55, color="#0072B2", zorder=5)
        for hi, val in gm["hits"]:
            if hi <= fi:
                axR.axvline(hi, color=("#009E73" if val > 0 else "#D55E00"), lw=1.8, alpha=0.85)
        axR.set_xlim(0, len(gm["V"])); axR.set_ylim(0, 1); axR.set_xlabel("frame"); axR.set_ylabel("win-probability  V(s)")
        axR.set_title(f"V = {gm['V'][fi]:.2f}   (green = my hit)", fontsize=10)
        return []

    anim = FuncAnimation(fig, draw, frames=len(gm["V"]), blit=False)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    anim.save(OUT, writer=FFMpegWriter(fps=fps, bitrate=2400)); plt.close(fig)
    print(f"saved {os.path.abspath(OUT)}  ({len(gm['V'])} frames, score {gm['score']}, variety {gm['variety']}/3, fires {gm['nfire']})")


def run():
    m = combat_model(dev); m.load_state_dict(torch.load(COMBAT_CKPT, map_location=dev)["model"]); m.eval()
    ck = torch.load(HEAD_CKPT, map_location=dev); V = VHead(ck["d_in"]).to(dev); V.load_state_dict(ck["sd"]); V.eval()
    pck = torch.load(POL_CKPT, map_location=dev); pi = Policy(pck["d_in"]).to(dev); pi.load_state_dict(pck["sd"]); pi.eval()
    tr = gen_head_dataset(m, 40000, 300, "trainHb2", vary_aim=True)
    R = Ridge(10.).fit(np.concatenate([e["raw"].reshape(-1, 32) for e in tr]), np.concatenate([e["pospx"].reshape(-1, 2) for e in tr]))
    print("scanning for a dynamic WINNING game (first-to-1; maneuvers + multiple shots)...", flush=True)
    best = None
    for seed in range(71000, 71120):
        gm = replay(m, V, pi, R, seed)
        if gm is None or gm["Y"] != 1 or len(gm["V"]) < 45:           # need a real buildup
            continue
        print(f"  win @{seed}: moves {gm['moves']}, fires {gm['nfire']}, len {len(gm['V'])}", flush=True)
        key = (min(gm["nfire"], 12), gm["moves"])                     # reward several shells (rollouts) + maneuvering
        if best is None or key > (min(best["nfire"], 12), best["moves"]):
            best = gm
        if min(best["nfire"], 12) >= 5 and best["moves"] >= 25 and len(best["V"]) >= 60:
            break
    build(best)


if __name__ == "__main__":
    run()
