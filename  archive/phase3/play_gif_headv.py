"""
"The model plays" GIF — the WINNING controller: V-MPC with the heading-aware value (oracle_rollout = learned value
+ planning given a good-enough transition; the Part-III result). The model decides every move (argmax over a true-
sim rollout scored by the learned heading-V). Overlays: live win-prob V(s) (heading-aware), the model's chosen
action, and the predicted enemy path. Honest label: the DEPLOYABLE world-model-rollout controller (vmpc) loses —
this shows the value+planning stack works GIVEN a good-enough transition.

    python play_gif_headv.py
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
from gate1 import dev
from value_model import VHead, make_states, K, _stack, STACK, STRIDE
import combat_value as cv
from heading_fix import oracle_rollout_h, vmpc_h, hv, gen_head_dataset, HEAD_CKPT
from stage2_policy import Policy, _state as pol_state, POL_CKPT, ACTS
TURN = 0.196; W, H = 200.0, 240.0; RES = 168; HZ = 5; DEPTH = 12
ANAME = {NOOP: "HOLD", FIRE: "FIRE", UP: "FWD", DOWN: "REV", LEFT: "LEFT", RIGHT: "RIGHT"}
RESDIR = os.path.join(_P0, "..", "results")


@torch.no_grad()
def pred_enemy(m, R, zprev, zcur, pres):
    pr = torch.from_numpy(pres[None]).float().to(dev); hist = [torch.from_numpy(zprev).float().to(dev), torch.from_numpy(zcur).float().to(dev)]
    out = []
    for _ in range(HZ):
        hist.append(hist[-1] + m.predictor(torch.stack(hist[-2:], 0)[None], torch.tensor([NOOP]).to(dev), present=pr)[0])
        out.append(R.predict(hist[-1][:4].cpu().numpy())[1])           # enemy slot decoded px
    return np.clip(np.array(out), [0, 0], [W, H])


@torch.no_grad()
def replay(m, V, R, seed, controller="oracle", pi=None, to=2, max_steps=600):
    g = CombatCore(CombatConfig(opp_fire_every=18, opp_fire_cone=0.25)); g.reset(seed)
    soft = []; grays = []; Z7 = []; heads = []; acts = []; epaths = []; sc = []; zprev = None; prev_a = NOOP
    for t in range(max_steps):
        sfull = render_soft(g, Renderer, h=RES, w=RES); grays.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0)
        posn, pres = cv._slots(g); a = NOOP
        if len(grays) > STACK:
            zc = m.bind_cond(torch.from_numpy(_stack(grays, len(grays) - 1)).float()[None].to(dev),
                             torch.from_numpy(posn[None]).float().to(dev), present=torch.from_numpy(pres[None]).float().to(dev))[0].cpu().numpy()
            if controller == "policy":
                a = ACTS[int(pi(torch.from_numpy(pol_state(zc, g, prev_a))[None].to(dev)).argmax(-1).item())]
                epaths.append(pred_enemy(m, R, zprev, zc, pres) if zprev is not None else None)
            elif zprev is not None:
                a = (oracle_rollout_h(m, V, grays, g, zc[:4].reshape(-1), hv(g.pth, g.eth), DEPTH) if controller == "oracle"
                     else vmpc_h(m, V, zprev, zc, pres, g.pth, g.eth, DEPTH))
                epaths.append(pred_enemy(m, R, zprev, zc, pres))
            else:
                epaths.append(None)
            Z7.append(zc); heads.append(hv(g.pth, g.eth)); acts.append(a); soft.append(sfull); sc.append((g.score_me, g.score_opp)); zprev = zc
        prev_a = a
        g.step(int(a))
        if max(g.score_me, g.score_opp) >= to:
            break
    if len(Z7) < 8:
        return None
    Z7 = np.array(Z7, np.float32); head = np.array(heads, np.float32)
    rawh = np.concatenate([Z7[:, :4].reshape(len(Z7), -1), head], 1)
    Wt = torch.from_numpy(make_states({"Z": rawh})).to(dev); Vseq = torch.sigmoid(V(Wt)).cpu().numpy()
    off = K - 1
    sd = np.array([a - b for a, b in sc])
    hits = [(i - off, int(np.sign(sd[i] - sd[i - 1]))) for i in range(1, len(sd)) if sd[i] != sd[i - 1] and i - off >= 0]
    return dict(soft=soft[off:off + len(Vseq)], V=Vseq, acts=acts[off:off + len(Vseq)], epaths=epaths[off:off + len(Vseq)],
                hits=hits, Y=int(g.score_me > g.score_opp), score=(g.score_me, g.score_opp))


def build(games, stride=2, fps=12):
    flat = []
    for gi, gm in enumerate(games):
        flat += [(gi, fi) for fi in range(0, len(gm["V"]), stride)] + [(gi, len(gm["V"]) - 1)] * (fps // 2)
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(8.6, 4.1), gridspec_kw={"width_ratios": [1, 1.12]}); sx, sy = RES / W, RES / H

    def draw(k):
        gi, fi = flat[k]; gm = games[gi]; axL.clear(); axR.clear()
        axL.imshow(gm["soft"][fi]); axL.axis("off")
        ep = gm["epaths"][fi]
        if ep is not None:
            axL.plot(ep[:, 0] * sx, ep[:, 1] * sy, "-", color="#56B4E9", lw=1.8, alpha=0.9)
        axL.text(0.03, 0.04, f"model action: {ANAME[gm['acts'][fi]]}", transform=axL.transAxes, fontsize=10, fontweight="bold",
                 color="w", bbox=dict(boxstyle="round", fc="#222", ec="none", alpha=0.7))
        won = gm["Y"] == 1; res = "WIN" if won else "LOSS" if gm["score"][0] < gm["score"][1] else "DRAW"
        axL.set_title(f"Game {gi+1}  ·  {LABEL}  (the MODEL decides)\n"
                      f"final {gm['score'][0]}–{gm['score'][1]} ({res})  · cyan = predicted enemy path", fontsize=8.0)
        v = gm["V"][:fi + 1]; x = np.arange(len(v))
        axR.plot(x, v, color="#0072B2", lw=2.0)
        axR.fill_between(x, 0.5, v, where=(v >= 0.5), color="#0072B2", alpha=0.18)
        axR.fill_between(x, 0.5, v, where=(v < 0.5), color="#D55E00", alpha=0.18)
        axR.axhline(0.5, color="#999", ls="--", lw=1); axR.scatter([fi], [gm["V"][fi]], s=55, color="#0072B2", zorder=5)
        for hi, val in gm["hits"]:
            if hi <= fi:
                axR.axvline(hi, color=("#009E73" if val > 0 else "#D55E00"), lw=1.6, alpha=0.8)
        axR.set_xlim(0, len(gm["V"])); axR.set_ylim(0, 1); axR.set_xlabel("frame"); axR.set_ylabel("win-probability  V(s)")
        axR.set_title(f"V = {gm['V'][fi]:.2f}  (green = my hit, orange = enemy hit)", fontsize=10)
        return []

    anim = FuncAnimation(fig, draw, frames=len(flat), blit=False)
    os.makedirs(os.path.dirname(OUT), exist_ok=True); anim.save(OUT, writer=PillowWriter(fps=fps)); plt.close(fig)
    print(f"saved {os.path.abspath(OUT)}  ({len(flat)} frames, {len(games)} games: {[g['score'] for g in games]})")


def run(controller="oracle", n_games=3):
    global LABEL, OUT
    m = combat_model(dev); m.load_state_dict(torch.load(COMBAT_CKPT, map_location=dev)["model"]); m.eval()
    ck = torch.load(HEAD_CKPT, map_location=dev); V = VHead(ck["d_in"]).to(dev); V.load_state_dict(ck["sd"]); V.eval()
    tr = gen_head_dataset(m, 40000, 300, "trainHb2", vary_aim=True)
    R = Ridge(10.).fit(np.concatenate([e["raw"].reshape(-1, 32) for e in tr]), np.concatenate([e["pospx"].reshape(-1, 2) for e in tr]))
    pi = None
    if controller == "policy":
        pck = torch.load(POL_CKPT, map_location=dev); pi = Policy(pck["d_in"]).to(dev); pi.load_state_dict(pck["sd"]); pi.eval()
        LABEL = "LEARNED policy — reactive, no rollout (the MODEL plays)"; OUT = os.path.join(RESDIR, "combat_policy_plays.gif"); want_win = True
    elif controller == "oracle":
        LABEL = "V-MPC: value+planning, GOOD transition (true-sim)"; OUT = os.path.join(RESDIR, "combat_model_plays.gif"); want_win = True
    else:
        LABEL = "V-MPC: DEPLOYABLE (world-model rollout) — rollout-precision-bound"; OUT = os.path.join(RESDIR, "combat_vmpc_plays.gif"); want_win = False
    print(f"replaying — controller={controller}, {n_games} games ({'WINS' if want_win else 'decisive games — it loses, honest'})...", flush=True)
    games = []; seed = 71000
    while len(games) < n_games and seed < 71000 + 30 * n_games:
        gm = replay(m, V, R, seed, controller=controller, pi=pi); seed += 1
        if gm is None:
            continue
        if (want_win and gm["Y"] == 1) or (not want_win and gm["score"][0] != gm["score"][1]):
            games.append(gm); print(f"  @seed {seed-1}: {gm['score']}", flush=True)
    build(games)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "oracle", int(sys.argv[2]) if len(sys.argv) > 2 else 3)
