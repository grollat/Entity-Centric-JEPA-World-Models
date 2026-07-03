"""
CLOSE THE LOOP — the world model + value function DECIDE the action (no aim policy). At each step: for every
candidate action a, the relational predictor imagines the next slot-state ŝ'(a), the value head scores V(ŝ'(a)),
and we EXECUTE argmax_a V(ŝ'(a)) — a 1-step value-MPC (V is the value function → it summarizes the long horizon,
so 1-step is the proper depth). True-position slot-state (isolates the PLANNING from perception; perception is
validated separately in phase0). Measure win-rate vs the engaged enemy + the FIRE-rate (the pre-flagged risk: the
predictor may not model the FIRE→shell-spawn birth, so V-MPC could align well but under-fire).

    python play_loop.py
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
from value_model import _stack, STACK, STRIDE
import combat_value as cv
import copy
from sklearn.linear_model import Ridge
ACTS = [NOOP, FIRE, UP, DOWN, LEFT, RIGHT]; TURN = 0.196; W, H = 200.0, 240.0


def _wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def h_true(g):
    """heading-AWARE win-heuristic on the TRUE game state (oracle value). Rewards aiming at the enemy, them not
    aiming at me, my shell near them, their shell not near me, and any score gained in the rollout."""
    dx, dy = g.ex - g.px, g.ey - g.py
    em = abs(_wrap(np.arctan2(dy, dx) - g.pth)); eo = abs(_wrap(np.arctan2(-dy, -dx) - g.eth))
    v = -1.5 * em + 1.0 * eo + 8.0 * (g.score_me - g.score_opp)
    for s in g.shells:
        if s["owner"] == 0:
            v += 2.5 * max(0, 1 - np.hypot(s["x"] - g.ex, s["y"] - g.ey) / 60)
        else:
            v -= 3.0 * max(0, 1 - np.hypot(s["x"] - g.px, s["y"] - g.py) / 50)
    return v


def h_pos(dec):
    """position-ONLY heuristic on decoded slot positions (the world-model state carries NO heading)."""
    p, e, ms, es = dec[0], dec[1], dec[2], dec[3]
    return (-0.005 * np.hypot(*(e - p)) + 2.5 * max(0, 1 - np.hypot(*(ms - e)) / 60) - 3.0 * max(0, 1 - np.hypot(*(es - p)) / 50))


@torch.no_grad()
def vmpc_action(m, V, zprev, zcur, pres, depth=1):
    """argmax_a V(ŝ'(a)). depth>1 commits action a for `depth` predicted steps then evaluates V."""
    raw_t = zcur[:4].reshape(-1); pr = torch.from_numpy(pres[None]).float().to(dev)
    zp = torch.from_numpy(zprev).float().to(dev); zc = torch.from_numpy(zcur).float().to(dev)
    best, bestv, vals = NOOP, -1.0, {}
    for a in ACTS:
        hist = [zp, zc]
        for _ in range(depth):
            zn = hist[-1] + m.predictor(torch.stack(hist[-2:], 0)[None], torch.tensor([a]).to(dev), present=pr)[0]
            hist.append(zn)
        w = torch.from_numpy(np.concatenate([raw_t, hist[-1][:4].reshape(-1).cpu().numpy()]))[None].float().to(dev)
        v = torch.sigmoid(V(w)).item(); vals[a] = v
        if v > bestv:
            bestv, best = v, a
    return best, vals


@torch.no_grad()
def oracle_rollout_action(m, V, grays, g, raw_t, depth):
    """TRUE-sim transition + LEARNED V: clone, roll the real sim (first action then NOOP), bind the true future, V.
    Renders only the TAIL (last STACK·STRIDE frames) so depth stays cheap."""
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
        w = torch.from_numpy(np.concatenate([raw_t, z[:4].reshape(-1)]))[None].float().to(dev)
        v = torch.sigmoid(V(w)).item()
        if v > bv:
            bv, best = v, a
    return best


@torch.no_grad()
def oracle_both_action(g, depth):
    """TRUE-sim transition + ORACLE heading-aware value (the 'perfect MPC' sanity)."""
    best, bv = NOOP, -1e9
    for a in ACTS:
        gc = copy.deepcopy(g)
        for k in range(depth):
            gc.step(a if k == 0 else NOOP)
        v = h_true(gc)
        if v > bv:
            bv, best = v, a
    return best


@torch.no_grad()
def oracle_v_action(m, R, zprev, zcur, pres, depth):
    """WORLD-MODEL transition + ORACLE (position) value: roll the predictor, decode positions, score with h_pos."""
    pr = torch.from_numpy(pres[None]).float().to(dev); z0 = torch.from_numpy(zprev).float().to(dev); z1 = torch.from_numpy(zcur).float().to(dev)
    best, bv = NOOP, -1e9
    for a in ACTS:
        hist = [z0, z1]
        for k in range(depth):
            hist.append(hist[-1] + m.predictor(torch.stack(hist[-2:], 0)[None], torch.tensor([a if k == 0 else NOOP]).to(dev), present=pr)[0])
        v = h_pos(R.predict(hist[-1][:4].cpu().numpy()))
        if v > bv:
            bv, best = v, a
    return best


@torch.no_grad()
def play(m, V, seed, policy, to=1, max_steps=600, depth=1, R=None):
    g = CombatCore(CombatConfig(opp_fire_every=18, opp_fire_cone=0.25)); g.reset(seed); rng = np.random.default_rng(seed)
    grays = []; zprev = None; fires = 0; steps = 0; bl = False; pv = (g.px, g.py)
    for t in range(max_steps):
        grays.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0)
        a = NOOP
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
                    a, _ = vmpc_action(m, V, zprev, zc, pres, depth)
                elif policy == "oracle_v":
                    a = oracle_v_action(m, R, zprev, zc, pres, depth)
                else:
                    a = oracle_rollout_action(m, V, grays, g, zc[:4].reshape(-1), depth)
            zprev = zc
        fires += int(a == FIRE); steps += 1
        g.step(int(a)); bl = (a == UP and (g.px, g.py) == pv); pv = (g.px, g.py)
        if max(g.score_me, g.score_opp) >= to:
            break
    return g.score_me, g.score_opp, fires, steps


def bench(m, V, policy, n=12, base=70000, depth=1, R=None):
    w = l = d = mh = gh = tf = ts = 0
    for ep in range(n):
        sm, so, fires, steps = play(m, V, base + ep, policy, depth=depth, R=R)
        if sm > so:
            w += 1
        elif so > sm:
            l += 1
        else:
            d += 1
        mh += sm; gh += so; tf += fires; ts += steps
    print(f"  {policy+('' if depth==1 else f'(d={depth})'):12s}: WON {w:2d} / LOST {l:2d} / DREW {d:2d}  "
          f"(my hits {mh}, got hit {gh})   FIRE-rate {100*tf/max(ts,1):.0f}%")
    return w, l, d


def run(depth=1):
    m = combat_model(dev); m.load_state_dict(torch.load(COMBAT_CKPT, map_location=dev)["model"]); m.eval()
    V = cv.load_value()
    train = cv.gen_dataset(m, 40000, 120, "train")                     # fit slot-latent→px readout for oracle_v
    R = Ridge(10.).fit(np.concatenate([e["raw"].reshape(-1, 32) for e in train]), np.concatenate([e["pospx"].reshape(-1, 2) for e in train]))
    print("=" * 86); print(f"ORACLE ABLATIONS — localize the bottleneck (transition × value), depth={depth}"); print("-" * 86)
    print("  TRANSITION × VALUE  (does the controller play well?):")
    bench(m, V, "vmpc", depth=depth, R=R)                              # world-model + learned V   (baseline)
    bench(m, V, "oracle_rollout", depth=depth, R=R)                    # TRUE sim   + learned V     (isolates rollout)
    bench(m, V, "oracle_v", depth=depth, R=R)                          # world-model + oracle value(isolates value)
    bench(m, V, "oracle_both", depth=depth, R=R)                       # TRUE sim   + oracle value  (perfect-MPC sanity)
    print("  " + "-" * 70 + "  (reference)")
    bench(m, V, "aim", R=R)
    bench(m, V, "random", R=R)
    print("=" * 86)


if __name__ == "__main__":
    import sys
    run(depth=int(sys.argv[1]) if len(sys.argv) > 1 else 1)
