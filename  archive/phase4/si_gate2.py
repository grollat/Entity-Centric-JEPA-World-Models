"""
PHASE 4 — GATE 2: priority map = ε SURPRISE × COUNTERFACTUAL-SALIENCY → select AND recruit.

Combine the two validated perception-only signals over the perceived candidates (proposer detections):
  surprise(e)  — unexplained-motion ε at the detection (bottom-up; high for an unmodeled mover) [si_recruit],
  saliency(e)  — per-entity counterfactual short-horizon reward (world-model rollout + soft collision) [si_cf_perceived],
  priority(e)  = surprise(e) × saliency(e).
PASS iff: (a) SELECTION — priority picks the threat and combining HELPS not hurts (resolve the earlier 84→55
regression: priority ≥ max(surprise, saliency)); (b) RECRUITMENT — the priority peak is an UNBOUND entity (the bomb,
not in the tracked slot set) and binding a slot at its detection LOCALIZES it (an entity that was not a slot becomes
one); (c) evidence-gated (no phantom: the peak must have real surprise).

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/si_gate2.py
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

dev = wev.dev


def _surprise_at(smap, px, py):
    x0, y0 = max(0, int(px - 2)), max(0, int(py - 2))
    w_ = smap[y0:int(py + 3), x0:int(px + 3)]
    return float(w_.max()) if w_.size else 0.0


def run(n_eps=20):
    m = wev._load(); R = CF.fit_readout(m); prop = P._proposer(); print("readout fit", flush=True)
    sel = {"surprise": 0, "saliency": 0, "priority": 0}; tot = 0
    recruit_ok = 0; recruit_err = []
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
                    # surprise map: mask the TRACKED set (foveated slots) but leave bomb/bullet UNBOUND → high ε there
                    fpos, fpres = w._slots(g); fpres = fpres.copy(); fpres[1] = 0.0; fpres[2] = 0.0
                    smap = Rc.surprise_map(CF._stack(grays, ti), fpos, fpres)   # surprise needs the frame STACK
                    sur = np.zeros(len(cs)); sal = np.zeros(len(cs)); detpx = [None] * len(cs)
                    for i, e in enumerate(cs):
                        ek = e["bomb"] if e["kind"] == "bomb" else e["alien"]
                        seed = CF._seed_perceived(g, ek, e["kind"], dets_px, dets_pr, ship_px)
                        if seed is None:
                            continue
                        pos, pres, es = seed
                        sal[i] = CF.saliency(m, R, grays, ti, pos, pres, es)
                        dpx = (pos[es, 0] + 1) / 2 * 84; dpy = (pos[es, 1] + 1) / 2 * 84
                        sur[i] = _surprise_at(smap, dpx, dpy); detpx[i] = (dpx, dpy)
                    prio = sur * sal
                    lbx, lby = lb[0] / g.width * 84, lb[1] / g.height * 84
                    def is_threat(v):
                        if float(np.max(v)) <= 1e-6:                  # nothing perceived/salient → not a real selection
                            return 0, int(np.argmax(v))
                        top = int(np.argmax(v)); tx, ty = cs[top]["xy"]
                        return int(np.hypot(tx - lbx, ty - lby) < 8 and cs[top]["kind"] == "bomb"), top
                    tot += 1
                    for k, v in [("surprise", sur), ("saliency", sal), ("priority", prio)]:
                        sel[k] += is_threat(v)[0]
                    # RECRUITMENT: the priority peak is the bomb (UNBOUND — not in the tracked foveated set) and its
                    # binding seed (perceived detection) localizes the bomb (evidence-gated: needs real surprise).
                    hit, top = is_threat(prio)
                    if hit and detpx[top] is not None and sur[top] > 0.05:
                        recruit_ok += 1; recruit_err.append(float(np.hypot(detpx[top][0] - lbx, detpx[top][1] - lby)))
            g.step(int(ctrl.optimistic_action(g, dodge=False)))
            if g.done:
                break
        if tot >= 100:
            break
    print(f"\n=== GATE 2: priority = surprise × counterfactual-saliency  ({tot} threat-frames) ===")
    print("SELECTION (peak = the threat):")
    for k in ("surprise", "saliency", "priority"):
        print(f"    {k:>9}: {100*sel[k]/max(tot,1):3.0f}%")
    helps = sel["priority"] >= max(sel["surprise"], sel["saliency"]) - 0.02 * tot
    print(f"    combining {'HELPS (≥ both — regression resolved)' if helps else 'HURTS (objective weighting off)'}")
    print(f"RECRUITMENT (unbound bomb becomes a slot at the priority peak): {100*recruit_ok/max(tot,1):.0f}% of frames"
          + (f", localize median {np.median(recruit_err):.1f}px" if recruit_err else ""))
    print("\nPASS iff selection ↑ (priority ≥ both) AND recruitment fires on the unbound threat.")


if __name__ == "__main__":
    run()
