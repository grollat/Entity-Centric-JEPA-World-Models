"""
STAGE 1 — heading-in-value fix + Gate 1 (the confirmation). The oracle 2×2 localized the controller bottleneck to
the VALUE being HEADING-BLIND (oracle_rollout=true-sim+learned-V won only 3/12; oracle_both=true-sim+heading-aware
won 10/12). Fix: append the FULL disambiguated heading [cosθ,sinθ] (player AND enemy) to V's state, retrain, and
re-run the EXACT 2×2. GATE 1 = oracle_rollout must jump from 3 toward oracle_both's 10. If it does, heading-in-state
is confirmed and we proceed to Stage 2; if not, STOP and re-diagnose.

    python heading_fix.py [depth]
"""
from __future__ import annotations
import os, sys, pickle
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_P1 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase1")
_P2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2")
_P0 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase0")
sys.path.insert(0, _P1); sys.path.insert(0, _P2); sys.path.insert(0, _P0)
import copy
from sim import Renderer
from sim.combat import CombatCore, CombatConfig
from sim.core import NOOP, FIRE, UP, DOWN, LEFT, RIGHT
from portability.combat_vc_ori import _model as combat_model, CKPT as COMBAT_CKPT
from gate1 import dev
from value_model import VHead, train_mc, train_td, make_states, gate1, evalV, K, _stack, STACK, STRIDE
import combat_value as cv
from play_loop import h_true, h_pos, oracle_both_action, oracle_v_action, ACTS
from sklearn.linear_model import Ridge
TURN = 0.196; HERE = os.path.dirname(os.path.abspath(__file__)); HEAD_CKPT = os.path.join(HERE, "combat_value_headV.pt")


def hv(pth, eth):
    return np.array([np.cos(pth), np.sin(pth), np.cos(eth), np.sin(eth)], np.float32)


def gen_head_dataset(m, base, n, name, vary_aim=False):
    """vary_aim → per-episode aim-noise ∈ U(0.2,2.5): spans AIMED→random so the data contains un-aimed→lost pairs
    (the counterfactual the fixed-aim policy hid). Off-policy, cheap — NOT self-play."""
    os.makedirs(cv.CACHE, exist_ok=True); p = os.path.join(cv.CACHE, f"{name}_{base}_{n}.pkl")
    if os.path.exists(p):
        with open(p, "rb") as f:
            return pickle.load(f)
    rng = np.random.default_rng(base + 12345)
    # half well-aimed (small bias → win), half systematically mis-aimed (large bias → lose) → aiming SEPARATES outcome
    biases = [(float(rng.uniform(-0.4, 0.4)) if rng.random() < 0.5 else float(rng.uniform(-2.6, 2.6))) for _ in range(n)]
    data = [d for d in (cv.gen_combat(m, base + i, with_roll=False, aim_noise=0.3, aim_bias=(biases[i] if vary_aim else 0.0)) for i in range(n)) if d]
    with open(p, "wb") as f:
        pickle.dump(data, f)
    return data


def _aim_check(data, tag):
    ae = []; aeY = [[], []]
    for e in data:
        hd = e["head"]; px = e["pospx"]; p = px[:, 0, :]; en = px[:, 1, :]
        br = np.arctan2(en[:, 1] - p[:, 1], en[:, 0] - p[:, 0]); ph = np.arctan2(hd[:, 1], hd[:, 0])
        err = np.abs((ph - br + np.pi) % (2 * np.pi) - np.pi); ae.append(err); aeY[e["Y"]].append(err.mean())
    ae = np.concatenate(ae)
    print(f"  [{tag}] aim-error med {np.degrees(np.median(ae)):.0f}° | badly-aimed(>60°) {100*np.mean(ae>np.radians(60)):.0f}%"
          f" | winners {np.degrees(np.mean(aeY[1])):.0f}° vs losers {np.degrees(np.mean(aeY[0])):.0f}°  "
          f"({'aiming SEPARATES outcome ✓' if np.mean(aeY[0])-np.mean(aeY[1]) > np.radians(8) else 'no separation ✗'})")


@torch.no_grad()
def vmpc_h(m, V, zprev, zcur, pres, pth, eth, depth):
    """world-model transition + heading-aware V. heading after action a is ANALYTIC (player turns by ±turn_step on
    step 0; enemy held — the world model doesn't roll heading)."""
    pr = torch.from_numpy(pres[None]).float().to(dev); z0 = torch.from_numpy(zprev).float().to(dev); z1 = torch.from_numpy(zcur).float().to(dev)
    raw_t = zcur[:4].reshape(-1); head_t = hv(pth, eth); best, bv = NOOP, -1.0
    for a in ACTS:
        hist = [z0, z1]
        for k in range(depth):
            hist.append(hist[-1] + m.predictor(torch.stack(hist[-2:], 0)[None], torch.tensor([a if k == 0 else NOOP]).to(dev), present=pr)[0])
        d = -TURN if a == LEFT else TURN if a == RIGHT else 0.0
        head_n = hv(pth + d, eth); raw_n = hist[-1][:4].reshape(-1).cpu().numpy()
        w = torch.from_numpy(np.concatenate([raw_t, head_t, raw_n, head_n]))[None].float().to(dev)
        v = torch.sigmoid(V(w)).item()
        if v > bv:
            bv, best = v, a
    return best


@torch.no_grad()
def oracle_rollout_h(m, V, grays, g, raw_t, head_t, depth):
    """TRUE-sim transition + heading-aware V (the GATE-1 row). Heading is the TRUE cloned future heading."""
    need = (STACK - 1) * STRIDE + 1; best, bv = NOOP, -1.0
    for a in ACTS:
        gc = copy.deepcopy(g); tail = []
        for k in range(depth):
            gc.step(a if k == 0 else NOOP)
            if k >= depth - need:
                tail.append(Renderer(gc, 84, 84, grayscale=True).render().astype(np.float32) / 255.0)
        while len(tail) < need:
            tail = [tail[0]] + tail
        posn, pres = cv._slots(gc)
        z = m.bind_cond(torch.from_numpy(_stack(tail, len(tail) - 1)).float()[None].to(dev),
                        torch.from_numpy(posn[None]).float().to(dev), present=torch.from_numpy(pres[None]).float().to(dev))[0].cpu().numpy()
        w = torch.from_numpy(np.concatenate([raw_t, head_t, z[:4].reshape(-1), hv(gc.pth, gc.eth)]))[None].float().to(dev)
        v = torch.sigmoid(V(w)).item()
        if v > bv:
            bv, best = v, a
    return best


@torch.no_grad()
def play_h(m, V, seed, policy, depth, R, to=1, max_steps=600):
    g = CombatCore(CombatConfig(opp_fire_every=18, opp_fire_cone=0.25)); g.reset(seed); rng = np.random.default_rng(seed)
    grays = []; zprev = None; fires = 0; steps = 0; bl = False; pv = (g.px, g.py)
    for t in range(max_steps):
        grays.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0); a = NOOP
        if policy == "random":
            a = int(rng.choice(ACTS))
        elif policy == "aim":
            err = (np.arctan2(g.ey - g.py, g.ex - g.px) - g.pth + np.pi) % (2 * np.pi) - np.pi
            a = LEFT if (bl and abs(err) < 0.6 * TURN) else (RIGHT if err > 0 else LEFT) if abs(err) > 0.6 * TURN else FIRE if g.pcool <= 0 else UP if np.hypot(g.ex - g.px, g.ey - g.py) > 45 else NOOP
        elif policy == "oracle_both":
            a = oracle_both_action(g, depth)
        elif policy in ("vmpc", "oracle_rollout", "oracle_v") and len(grays) > STACK:
            posn, pres = cv._slots(g)
            zc = m.bind_cond(torch.from_numpy(_stack(grays, len(grays) - 1)).float()[None].to(dev),
                             torch.from_numpy(posn[None]).float().to(dev), present=torch.from_numpy(pres[None]).float().to(dev))[0].cpu().numpy()
            if zprev is not None:
                if policy == "vmpc":
                    a = vmpc_h(m, V, zprev, zc, pres, g.pth, g.eth, depth)
                elif policy == "oracle_v":
                    a = oracle_v_action(m, R, zprev, zc, pres, depth)
                else:
                    a = oracle_rollout_h(m, V, grays, g, zc[:4].reshape(-1), hv(g.pth, g.eth), depth)
            zprev = zc
        fires += int(a == FIRE); steps += 1
        g.step(int(a)); bl = (a == UP and (g.px, g.py) == pv); pv = (g.px, g.py)
        if max(g.score_me, g.score_opp) >= to:
            break
    return g.score_me, g.score_opp, fires, steps


def bench_h(m, V, policy, R, n=12, base=70000, depth=14):
    w = l = d = mh = gh = tf = ts = 0
    for ep in range(n):
        sm, so, fires, steps = play_h(m, V, base + ep, policy, depth, R)
        w += sm > so; l += so > sm; d += sm == so; mh += sm; gh += so; tf += fires; ts += steps
    print(f"  {policy:16s}: WON {w:2d} / LOST {l:2d} / DREW {d:2d}  (my hits {mh}, got hit {gh})  FIRE {100*tf/max(ts,1):.0f}%")
    return w


def run(depth=14):
    m = combat_model(dev); m.load_state_dict(torch.load(COMBAT_CKPT, map_location=dev)["model"]); m.eval()
    print("gen WIDER balanced aiming-varied data (off-policy, NOT self-play) + readout...", flush=True)
    train = gen_head_dataset(m, 40000, 300, "trainHb2", vary_aim=True)   # wider; 50/50 competent-vs-mis-aimed (balanced)
    _aim_check(train, "train-wider")
    R = Ridge(10.).fit(np.concatenate([e["raw"].reshape(-1, 32) for e in train]), np.concatenate([e["pospx"].reshape(-1, 2) for e in train]))
    for e in train:
        e["Z"] = e["rawh"]
    d_in = K * train[0]["rawh"].shape[1]
    test = gen_head_dataset(m, 80000, 50, "testHb2", vary_aim=True)
    for e in test:
        e["Z"] = e["rawh"]
    for tag, trainer in [("MC", lambda: train_mc(train, d_in)), ("TD-16", lambda: train_td(train, d_in, n=16))]:
        print(f"  {len(train)} eps, d_in {d_in}; training heading-V ({tag})...", flush=True)
        V = trainer()
        print("-" * 80); gate1(evalV(V, test))
        if tag == "TD-16":
            torch.save({"sd": V.state_dict(), "d_in": d_in}, HEAD_CKPT)
        print(f"GATE 1 ({tag}) — 2×2 (depth={depth}); read BOTH oracle_rollout (ceiling) AND vmpc (value- vs rollout-limited):")
        for pol in ("oracle_both", "oracle_rollout", "oracle_v", "vmpc", "aim", "random"):
            bench_h(m, V, pol, R, depth=depth)
        print("=" * 80)


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 14)
