"""
Steps 4–5 — Combat value model: RAW k-window slot-state vs ROLLOUT-augmented (the pre-registered occurrent test).
The Pong pipeline is de-risked, so a Combat failure here is REPRESENTATION, not TD-code. Pre-registered prediction
(from the VC BFO card: occurrents read ≈chance from a single-frame slot decode): RAW reads coarse positional
advantage but its Gate-3 swings MISS the hit-events; ROLLOUT-augmented (append a short world-model rollout so
"shell reaches tank in k" is linearly readable) RECOVERS the hit-swings. Rollout is INFORMATION-NEUTRAL (a function
of s_t) → it cannot change the TD fixed point; it only re-features. Report raw-vs-rollout Gate 3 = the headline.

    python combat_value.py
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
from sim import Renderer
from sim.combat import CombatCore, CombatConfig
from sim.core import NOOP, FIRE, UP, DOWN, LEFT, RIGHT
from portability.combat_vc_ori import _model as combat_model, CKPT as COMBAT_CKPT
from portability.combat_vc import NS
from gate1 import dev
from value_model import _stack, train_mc, train_td, evalV, gate1, gate2, gate3, K, STACK, STRIDE
from data_audit import COMBAT_AIM_NOISE
TURN = 0.196; W, H = 200.0, 240.0
HORIZONS = [3, 6, 9]                                                    # shells move 3px/step → reaches a tank in a few


def _slots(g):
    """fixed 4-entity layout for a consistent value state: player, enemy, my-nearest-shell, enemy-nearest-shell."""
    pos = np.zeros((NS, 2), np.float32); pres = np.zeros(NS, np.float32)
    pos[0] = [g.px, g.py]; pos[1] = [g.ex, g.ey]; pres[0] = pres[1] = 1.0
    mine = [s for s in g.shells if s["owner"] == 0]; opp = [s for s in g.shells if s["owner"] == 1]
    if mine:
        s = min(mine, key=lambda s: np.hypot(s["x"] - g.ex, s["y"] - g.ey)); pos[2] = [s["x"], s["y"]]; pres[2] = 1.0
    if opp:
        s = min(opp, key=lambda s: np.hypot(s["x"] - g.px, s["y"] - g.py)); pos[3] = [s["x"], s["y"]]; pres[3] = 1.0
    posn = np.stack([pos[:, 0] / W * 2 - 1, pos[:, 1] / H * 2 - 1], -1).astype(np.float32)
    return posn, pres


@torch.no_grad()
def gen_combat(m, seed, to=2, max_steps=600, with_roll=True, aim_noise=None, aim_bias=0.0):
    an = COMBAT_AIM_NOISE if aim_noise is None else aim_noise          # per-step jitter
    # aim_bias = a per-episode SUSTAINED heading offset → systematically un-aimed episodes that LOSE (the
    # counterfactual the fixed-aim policy hid; zero-mean per-step noise averages out, a bias does not).
    g = CombatCore(CombatConfig(opp_fire_every=18, opp_fire_cone=0.25)); g.reset(seed); rng = np.random.default_rng(seed)
    grays = []; POS = []; PRES = []; sc = []; acts = []; ppos = []; eshell = []; heads = []; bl = False; pv = (g.px, g.py)
    for t in range(max_steps):
        grays.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0)
        posn, pres = _slots(g); POS.append(posn); PRES.append(pres); sc.append((g.score_me, g.score_opp))
        ppos.append([g.px, g.py]); heads.append([g.pth, g.eth])         # FULL disambiguated heading (player, enemy)
        opp = [s for s in g.shells if s["owner"] == 1]
        eshell.append(min([np.hypot(s["x"] - g.px, s["y"] - g.py) for s in opp]) if opp else 999.0)
        err = (np.arctan2(g.ey - g.py, g.ex - g.px) + aim_bias - g.pth + np.pi) % (2 * np.pi) - np.pi + rng.normal(0, an)
        a = LEFT if (bl and abs(err) < 0.6 * TURN) else (RIGHT if err > 0 else LEFT) if abs(err) > 0.6 * TURN else FIRE if g.pcool <= 0 else UP if np.hypot(g.ex - g.px, g.ey - g.py) > 45 else NOOP
        acts.append(int(a)); g.step(int(a)); bl = (a == UP and (g.px, g.py) == pv); pv = (g.px, g.py)
        if max(g.score_me, g.score_opp) >= to:
            break
    sc.append((g.score_me, g.score_opp))
    if g.score_me == g.score_opp:
        return None
    # bind 7-slot VC latents at the fixed layout
    Z7 = []
    for t in range(STACK, len(grays)):
        stk = torch.from_numpy(_stack(grays, t)).float()[None].to(dev)
        Z7.append(m.bind_cond(stk, torch.from_numpy(POS[t][None]).float().to(dev),
                              present=torch.from_numpy(PRES[t][None]).float().to(dev))[0].cpu().numpy())
    Z7 = np.array(Z7, np.float32); off = STACK; a_al = np.array(acts[off:off + len(Z7)])
    pres_al = np.array(PRES[off:off + len(Z7)]); ppos_al = np.array(ppos[off:off + len(Z7)]); esh_al = np.array(eshell[off:off + len(Z7)])
    raw = Z7[:, :4].reshape(len(Z7), -1)                               # 4-slot latent (128-d)
    hd = np.array(heads[off:off + len(Z7)], np.float32)                # (T,2) [player, enemy] heading
    head = np.stack([np.cos(hd[:, 0]), np.sin(hd[:, 0]), np.cos(hd[:, 1]), np.sin(hd[:, 1])], -1).astype(np.float32)  # full disambiguated
    if with_roll:
        # ROLLOUT-augment: roll the VC predictor forward, append predicted 4-slot latents at HORIZONS
        roll_feats = []
        for t in range(len(Z7)):
            if t < 1:
                roll_feats.append(np.zeros(4 * 32 * len(HORIZONS), np.float32)); continue
            hist = [torch.from_numpy(Z7[t - 1]).float().to(dev), torch.from_numpy(Z7[t]).float().to(dev)]
            pr = torch.from_numpy(pres_al[t][None]).float().to(dev); feats = []
            for k in range(1, max(HORIZONS) + 1):
                win = torch.stack(hist[-2:], 0)[None]
                act = torch.tensor([a_al[min(t + k - 1, len(a_al) - 1)]]).to(dev)
                znext = hist[-1] + m.predictor(win, act, present=pr)[0]
                hist.append(znext)
                if k in HORIZONS:
                    feats.append(znext[:4].reshape(-1).cpu().numpy())
            roll_feats.append(np.concatenate(feats))
        roll = np.concatenate([raw, np.array(roll_feats, np.float32)], 1)
    else:
        roll = raw                                                     # Stage-1 (heading) fast path: skip the rollout
    sc = np.array(sc[off:off + len(Z7) + 1]); sd = (sc[:, 0] - sc[:, 1]).astype(np.float32)[:len(Z7)]
    events, evval = [], []
    for t in range(1, len(sd)):
        if sd[t] != sd[t - 1]:
            events.append(t); evval.append(int(np.sign(sd[t] - sd[t - 1])))
    # decisive dodge: enemy shell came within 12px of player then NO hit in next 3 frames while player moving
    for t in range(1, len(esh_al) - 3):
        if esh_al[t] < 12 and np.all(sd[t + 1:t + 4] == sd[t]) and np.hypot(*(ppos_al[t] - ppos_al[t - 1])) > 0.5:
            events.append(t); evval.append(0)
    lead = [t for t in range(1, len(sd)) if np.sign(sd[t]) != np.sign(sd[t - 1]) and np.sign(sd[t]) != 0]
    order = np.argsort(events); events = list(np.array(events)[order]); evval = list(np.array(evval)[order])
    pos_al = np.array(POS[off:off + len(Z7)])[:, :4]; pospx = ((pos_al + 1) / 2 * np.array([W, H])).astype(np.float32)
    return dict(raw=raw, roll=roll, head=head, rawh=np.concatenate([raw, head], 1), Y=int(g.score_me > g.score_opp),
                sd=sd, events=events, evval=evval, lead=lead, pospx=pospx, n=len(Z7))


import pickle
from value_model import VHead
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
RAW_CKPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "combat_value_raw.pt")


def gen_dataset(m, base, n, name):
    """generate (or load from cache) the bound-latent + rollout episode dataset — the slow data-gen runs ONCE."""
    os.makedirs(CACHE, exist_ok=True); p = os.path.join(CACHE, f"{name}_{base}_{n}.pkl")
    if os.path.exists(p):
        with open(p, "rb") as f:
            return pickle.load(f)
    data = [d for d in (gen_combat(m, base + i) for i in range(n)) if d]
    with open(p, "wb") as f:
        pickle.dump(data, f)
    return data


def load_value():
    """load the trained raw-state value head (saved by run())."""
    ck = torch.load(RAW_CKPT, map_location=dev); V = VHead(ck["d_in"]).to(dev); V.load_state_dict(ck["sd"]); V.eval()
    return V


def run(n_train=120, n_test=60):
    m = combat_model(dev); m.load_state_dict(torch.load(COMBAT_CKPT, map_location=dev)["model"]); m.eval()
    print("loading/generating Combat data (cached after first run)...", flush=True)
    train = gen_dataset(m, 40000, n_train, "train"); test = gen_dataset(m, 60000, n_test, "test")
    print(f"  train {len(train)} eps, test {len(test)} eps, win-rate {np.mean([e['Y'] for e in train]):.2f}, "
          f"mean events/ep {np.mean([len(e['events']) for e in train]):.1f}")
    for rep, name in [("raw", "RAW k-window slot-state (positions only)"),
                      ("roll", "ROLLOUT-augmented (world-model lookahead)")]:
        for e in train + test:
            e["Z"] = e[rep]
        d_in = K * train[0][rep].shape[1]
        V = train_mc(train, d_in); ev = evalV(V, test)
        if rep == "raw":
            torch.save({"sd": V.state_dict(), "d_in": d_in}, RAW_CKPT)   # reusable by play_gif / next rungs
        print("=" * 74); print(f"COMBAT MC — {name}"); print("-" * 74)
        gate1(ev); gate2(ev); gate3(ev)
    print("=" * 74)


if __name__ == "__main__":
    run()
