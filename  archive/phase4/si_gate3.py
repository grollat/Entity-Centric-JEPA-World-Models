"""
PHASE 4 — GATE 3: distractor resistance / return-to-goal (transient surprise + IOR).

Biology: surprise is a TRANSIENT orienting boost (an unexpected thing grabs the fovea); the OBJECTIVE
(counterfactual-reward saliency) is the PERSISTENT driver. A surprise spikes the priority, the fovea checks it, and
if it proves goal-IRRELEVANT (≈zero saliency) its boost decays + inhibition-of-return suppresses it → attention
RETURNS to the goal-relevant slot. Temporal priority:  prio(e,t) = saliency(e) + boost(e,t) − ior(e,t),
boost = transient surprise (decays), ior set when a foveated entity is dismissed (low saliency).

Test: on real threat-frames (a high-saliency bomb present), inject an IRRELEVANT distractor (surprise = 2×max,
saliency = 0) and run the attention loop. PASS iff the distractor CAPTURES briefly (orienting) then attention
RETURNS to the goal (the bomb) and the distractor is not held / not persistently recruited.

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/si_gate3.py
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import GAMES, Renderer
import si_world as w
import si_world_eval as wev
import si_control as ctrl
import si_counterfactual as cf
import si_cf_perceived as CF
import si_recruit as Rc
import si_perceived_value as P
from si_gate2 import _surprise_at

dev = wev.dev


def collect(n_eps=12, n_frames=30):
    """real threat-frames with per-candidate (surprise, saliency) + the bomb index (compute the expensive rollout once)."""
    m = wev._load(); R = CF.fit_readout(m); prop = P._proposer(); out = []
    for ep in range(n_eps):
        g = GAMES["space_invaders"](); g.reset(ep); grays = []; prev = None
        for t in range(2400):
            grays.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0)
            _, _, _, prev = P.perceive(g, prop, prev)
            if g.bombs and len(grays) > w.STACK:
                lb = cf.lethal_bomb(g)
                if lb is not None:
                    ti = len(grays) - 1; cs = cf.candidates(g)
                    dets_px = (prev["kp"] + 1) / 2 * 84; dets_pr = prev["pres"]
                    sd = np.hypot(dets_px[:, 0] - g.px / g.width * 84, dets_px[:, 1] - g.cfg.ship_y / g.height * 84) + (dets_pr < 0.3) * 999
                    sj = int(np.argmin(sd)); ship_px = dets_px[sj] if sd[sj] < 12 else None
                    fpos, fpres = w._slots(g); fpres = fpres.copy(); fpres[1] = 0.0; fpres[2] = 0.0
                    smap = Rc.surprise_map(CF._stack(grays, ti), fpos, fpres)
                    sur = np.zeros(len(cs)); sal = np.zeros(len(cs))
                    for i, e in enumerate(cs):
                        ek = e["bomb"] if e["kind"] == "bomb" else e["alien"]
                        seed = CF._seed_perceived(g, ek, e["kind"], dets_px, dets_pr, ship_px)
                        if seed is None:
                            continue
                        pos, pres, es = seed; sal[i] = CF.saliency(m, R, grays, ti, pos, pres, es)
                        sur[i] = _surprise_at(smap, (pos[es, 0] + 1) / 2 * 84, (pos[es, 1] + 1) / 2 * 84)
                    lbx, lby = lb[0] / g.width * 84, lb[1] / g.height * 84
                    bi = int(np.argmin([np.hypot(c["xy"][0] - lbx, c["xy"][1] - lby) for c in cs]))
                    if sal.max() > 0.5:                         # a real, perceived threat present
                        out.append(dict(sur=sur, sal=sal, bomb=bi))
            g.step(int(ctrl.optimistic_action(g, dodge=False)))
            if g.done or len(out) >= n_frames:
                break
        if len(out) >= n_frames:
            break
    return out


def attend(sal, sur, T=12, decay=0.5, ior_fade=0.5):
    """temporal attention: prio = persistent saliency + transient surprise-boost − inhibition-of-return. The boost is
    scaled to the saliency range (a strong NOVEL surprise can momentarily out-compete a known goal — exogenous
    capture), so a looming distractor grabs the fovea for a frame, is assessed (≈0 saliency) → IOR + boost decays →
    the persistent objective re-wins. Magnitudes matched: GAIN·max(surprise) ≈ 1.4× the strongest saliency."""
    smax = max(sal.max(), 1e-6); GAIN = 1.4 * smax / max(sur.max(), 1e-6); IOR = 1.5 * smax
    boost = GAIN * sur.astype(float); ior = np.zeros(len(sal)); thr = 0.3 * smax; fov = []
    for _ in range(T):
        f = int(np.argmax(sal + boost - ior)); fov.append(f)
        if sal[f] < thr:                                       # dismiss an irrelevant fixation → IOR + kill its boost
            ior[f] = IOR; boost[f] = 0.0
        boost *= decay; ior = np.maximum(ior - ior_fade * smax, 0)   # surprise is transient; IOR fades
    return fov


def run():
    import pickle
    cachef = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache_gate3.pkl")
    if os.path.exists(cachef):
        data = pickle.load(open(cachef, "rb"))
    else:
        data = collect(); pickle.dump(data, open(cachef, "wb"))
    print(f"collected {len(data)} threat-frames", flush=True)
    captured = brief = returned = held_product = 0
    for d in data:
        sur, sal, bi = d["sur"].copy(), d["sal"].copy(), d["bomb"]
        # inject an OVERWHELMING irrelevant distractor: a sudden looming surprise, ZERO counterfactual saliency
        sur = np.append(sur, 5.0 * max(sur.max(), 1e-3)); sal = np.append(sal, 0.0); di = len(sal) - 1
        fov = attend(sal, sur)
        cap = [i for i, f in enumerate(fov) if f == di]
        captured += int(len(cap) >= 1)                          # orienting: the surprise grabbed the fovea at all
        brief += int(len(cap) <= 2)                             # but only briefly
        returned += int(fov[-1] == bi)                          # and attention ended on the goal (the bomb)
        # contrast: pure product surprise×saliency never even orients (distractor saliency 0 → priority 0)
        held_product += int(int(np.argmax(sur * sal)) == di)
    n = max(len(data), 1)
    print(f"\n=== GATE 3: distractor resistance / return-to-goal  ({len(data)} frames) ===")
    print(f"  distractor CAPTURES briefly (orienting):   {100*captured/n:3.0f}%  (transient surprise grabs the fovea)")
    print(f"  capture is BRIEF (≤2 frames):              {100*brief/n:3.0f}%")
    print(f"  attention RETURNS to the goal (the bomb):  {100*returned/n:3.0f}%  (persistent objective wins)")
    print(f"  [pure product would hold the distractor:   {100*held_product/n:3.0f}%  — never orients, trivially 'resistant']")
    print("\nPASS iff capture is brief AND attention returns to the goal — surprise orients, the objective drives steady-state.")


if __name__ == "__main__":
    run()
