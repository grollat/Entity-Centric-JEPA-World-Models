"""
Win-probability + world-model-prediction "broadcast graphic": the AI plays Combat (aim policy = the value model's
π_data) and we overlay, per frame:
  • live win-probability V(s_t)  (right panel)
  • PREDICTED enemy position (roll the relational predictor forward, decode the enemy slot)   — cyan
  • PREDICTED shell trajectories (roll + decode the shell slots)                                — yellow
  • PREDICTED best action via 1-step V-MPC (argmax_a V of the predicted next state)             — label
A few games → one GIF. (The MPC label is a preview of the V→controller coupling — V is the evaluator.)

    python play_gif.py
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
from matplotlib.animation import FuncAnimation, PillowWriter
from sklearn.linear_model import Ridge
from sim import Renderer
from sim.combat import CombatCore, CombatConfig
from sim.core import NOOP, FIRE, UP, DOWN, LEFT, RIGHT
from softcolor import render_soft
from portability.combat_vc_ori import _model as combat_model, CKPT as COMBAT_CKPT
from portability.combat_vc import NS
from gate1 import dev
from value_model import train_mc, make_states, K, _stack, STACK, STRIDE
import combat_value as cv
from play_loop import vmpc_action
TURN = 0.196; W, H = 200.0, 240.0; RES = 168
OUT = os.path.join(_P0, "..", "results", "combat_winprob.gif")
ACTS = [NOOP, FIRE, UP, DOWN, LEFT, RIGHT]; ANAME = {NOOP: "HOLD", FIRE: "FIRE", UP: "FWD", DOWN: "REV", LEFT: "LEFT", RIGHT: "RIGHT"}
HZ = 5                                                                  # rollout horizon (short → trustworthy, no drift)


def fit_readout(train):
    X = np.concatenate([e["raw"].reshape(-1, 32) for e in train]); Y = np.concatenate([e["pospx"].reshape(-1, 2) for e in train])
    return Ridge(10.).fit(X, Y)                                         # slot latent (32) → (x,y) px


@torch.no_grad()
def _predict(m, V, R, z_prev, z_cur, pres):
    """from bound slots (NS,32) at t-1,t: roll enemy+shell trajectories (NOOP) and pick the V-MPC best action."""
    zp = torch.from_numpy(z_prev).float().to(dev); zc = torch.from_numpy(z_cur).float().to(dev)
    pr = torch.from_numpy(pres[None]).float().to(dev)
    # roll forward under HOLD → predicted enemy + shell trajectories
    hist = [zp, zc]; enemy = []; sh_mine = []; sh_opp = []
    for k in range(HZ):
        win = torch.stack(hist[-2:], 0)[None]
        zn = hist[-1] + m.predictor(win, torch.tensor([NOOP]).to(dev), present=pr)[0]; hist.append(zn)
        dec = R.predict(zn[:4].cpu().numpy())                          # (4,2) px
        enemy.append(dec[1]); sh_mine.append(dec[2]); sh_opp.append(dec[3])
    # 1-step V-MPC: value of taking each action (predicted next-state win-prob)
    raw_t = z_cur[:4].reshape(-1); best, bestv = NOOP, -1
    for a in ACTS:
        zn = zc + m.predictor(torch.stack([zp, zc], 0)[None], torch.tensor([a]).to(dev), present=pr)[0]
        win = torch.from_numpy(np.concatenate([raw_t, zn[:4].reshape(-1).cpu().numpy()]))[None].float().to(dev)
        v = torch.sigmoid(V(win)).item()
        if v > bestv:
            bestv, best = v, a
    return np.array(enemy), np.array(sh_mine), np.array(sh_opp), best, bestv


@torch.no_grad()
def replay(m, V, R, seed, to=2, max_steps=600):
    """the V-MPC CONTROLLER drives every move (the model decides — no aim policy)."""
    g = CombatCore(CombatConfig(opp_fire_every=18, opp_fire_cone=0.25)); g.reset(seed)
    soft = []; grays = []; Z7 = []; PRES = []; sc = []; zprev = None
    for t in range(max_steps):
        sfull = render_soft(g, Renderer, h=RES, w=RES)
        grays.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0)
        posn, pres = cv._slots(g); a = NOOP
        if len(grays) > STACK:                                         # bind current state; V-MPC chooses the move
            zc = m.bind_cond(torch.from_numpy(_stack(grays, len(grays) - 1)).float()[None].to(dev),
                             torch.from_numpy(posn[None]).float().to(dev), present=torch.from_numpy(pres[None]).float().to(dev))[0].cpu().numpy()
            if zprev is not None:
                a, _ = vmpc_action(m, V, zprev, zc, pres)
            Z7.append(zc); PRES.append(pres[:NS]); soft.append(sfull); sc.append((g.score_me, g.score_opp)); zprev = zc
        g.step(int(a))
        if max(g.score_me, g.score_opp) >= to:
            break
    if len(Z7) < 6:
        return None
    Z7 = np.array(Z7, np.float32); raw = Z7[:, :4].reshape(len(Z7), -1)
    Wt = torch.from_numpy(make_states({"Z": raw})).to(dev); Vseq = torch.sigmoid(V(Wt)).cpu().numpy()
    sfx = np.array(soft[K - 1:K - 1 + len(Vseq)]); pres_al = np.array(PRES[K - 1:K - 1 + len(Vseq)])
    preds = []
    for i in range(len(Vseq)):
        zi = (K - 1) + i
        preds.append(_predict(m, V, R, Z7[zi - 1], Z7[zi], pres_al[i]) if zi >= 1 else None)
    scA = np.array(sc[K - 1:K - 1 + len(Vseq) + 1] + [sc[-1]])[: len(Vseq) + 1]; sd = scA[:, 0] - scA[:, 1]
    hits = [(i, int(np.sign(sd[i] - sd[i - 1]))) for i in range(1, min(len(sd), len(Vseq))) if sd[i] != sd[i - 1]]
    dv = np.abs(np.diff(Vseq)); pivot = int(np.argmax(dv)) + 1 if len(dv) else 0
    return dict(soft=sfx, V=Vseq, hits=hits, Y=int(g.score_me > g.score_opp), pivot=pivot, score=(g.score_me, g.score_opp),
                preds=preds, pres=pres_al)


def build(games, stride=2, fps=12):
    flat = []
    for gi, gm in enumerate(games):
        flat += [(gi, fi) for fi in range(0, len(gm["V"]), stride)]
        flat += [(gi, len(gm["V"]) - 1)] * (fps // 2)
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(8.6, 4.1), gridspec_kw={"width_ratios": [1, 1.12]})
    sx, sy = RES / W, RES / H

    def draw(k):
        gi, fi = flat[k]; gm = games[gi]; axL.clear(); axR.clear()
        axL.imshow(gm["soft"][fi]); axL.axis("off")
        pr = gm["preds"][fi]
        clip = lambda p: np.clip(p, [0, 0], [W, H])                    # keep predictions on the playfield
        if pr is not None:
            enemy, shm, sho, best, bestv = pr; enemy = clip(enemy)
            axL.plot(enemy[:, 0] * sx, enemy[:, 1] * sy, "-", color="#56B4E9", lw=1.8, alpha=0.9)   # predicted enemy path
            axL.scatter([enemy[-1, 0] * sx], [enemy[-1, 1] * sy], s=45, facecolors="none", edgecolors="#56B4E9", lw=2)
            if gm["pres"][fi, 2] > 0.5:
                shm = clip(shm); axL.plot(shm[:, 0] * sx, shm[:, 1] * sy, "-", color="#F0E442", lw=1.6, alpha=0.9)   # my shell
            if gm["pres"][fi, 3] > 0.5:
                sho = clip(sho); axL.plot(sho[:, 0] * sx, sho[:, 1] * sy, "--", color="#E69F00", lw=1.6, alpha=0.9)  # enemy shell
            axL.text(0.03, 0.04, f"model action: {ANAME[best]}", transform=axL.transAxes, fontsize=10, fontweight="bold",
                     color="w", bbox=dict(boxstyle="round", fc="#222", ec="none", alpha=0.7))
        won = gm["Y"] == 1
        axL.set_title(f"Game {gi+1}  ·  CONTROLLER = V-MPC (the MODEL decides every move)\n"
                      f"final {gm['score'][0]}–{gm['score'][1]} ({'WIN' if won else 'LOSS' if gm['score'][0] < gm['score'][1] else 'DRAW'})"
                      "  · cyan=pred enemy · yellow/orange=pred shells", fontsize=8.5)
        v = gm["V"][:fi + 1]; x = np.arange(len(v))
        axR.plot(x, v, color="#0072B2", lw=2.0)
        axR.fill_between(x, 0.5, v, where=(v >= 0.5), color="#0072B2", alpha=0.18)
        axR.fill_between(x, 0.5, v, where=(v < 0.5), color="#D55E00", alpha=0.18)
        axR.axhline(0.5, color="#999", ls="--", lw=1); axR.scatter([fi], [gm["V"][fi]], s=55, color="#0072B2", zorder=5)
        for hi, val in gm["hits"]:
            if hi <= fi:
                axR.axvline(hi, color=("#009E73" if val > 0 else "#D55E00"), lw=1.6, alpha=0.8)
        if gm["pivot"] <= fi:
            axR.scatter([gm["pivot"]], [gm["V"][gm["pivot"]]], marker="*", s=200, color="#E69F00", edgecolors="k", zorder=6, label="biggest swing δ")
            axR.legend(loc="lower left", fontsize=8)
        axR.set_xlim(0, len(gm["V"])); axR.set_ylim(0, 1)
        axR.set_ylabel("win-probability  V(s)"); axR.set_xlabel("frame")
        axR.set_title(f"V = {gm['V'][fi]:.2f}   (green=my hit, orange=enemy hit)", fontsize=10)
        return []

    anim = FuncAnimation(fig, draw, frames=len(flat), blit=False)
    os.makedirs(os.path.dirname(OUT), exist_ok=True); anim.save(OUT, writer=PillowWriter(fps=fps)); plt.close(fig)
    print(f"saved {os.path.abspath(OUT)}  ({len(flat)} frames, {len(games)} games)")


def run():
    m = combat_model(dev); m.load_state_dict(torch.load(COMBAT_CKPT, map_location=dev)["model"]); m.eval()
    print("loading cached data + value model...", flush=True)
    train = cv.gen_dataset(m, 40000, 120, "train"); R = fit_readout(train)
    if os.path.exists(cv.RAW_CKPT):
        V = cv.load_value()
    else:
        for e in train:
            e["Z"] = e["raw"]
        V = train_mc(train, K * train[0]["raw"].shape[1]); torch.save({"sd": V.state_dict(), "d_in": K * train[0]["raw"].shape[1]}, cv.RAW_CKPT)
    print("replaying display games — V-MPC controller driving (the model decides)...", flush=True)
    games = []; seed = 65000
    while len(games) < 3 and seed < 65060:
        gm = replay(m, V, R, seed); seed += 1
        if gm is not None and len(gm["V"]) > 20:                       # take any outcome (the model mostly loses — honest)
            games.append(gm)
    build(games)


if __name__ == "__main__":
    run()
