"""
A2 — Pac-Man perceived-seed probe (go/no-go). Scores the proposer_pacman detections vs the eval-only groundtruth
(config.role_slots: [pacman, ghost0..3]; pellets/walls are FIELD, not scored). Reports GHOST recall specifically
(the movers that must become slots) + Pac-Man recall + precision + median match error. Bar: ghost recall ≳0.7.

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python full_architecture/pacman_probe.py
"""
from __future__ import annotations
import os, sys
import numpy as np
from scipy.optimize import linear_sum_assignment
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, "phase0"), os.path.join(_ROOT, "phase1"), os.path.join(_ROOT, "phase2"),
           os.path.join(_ROOT, "phase5"), os.path.dirname(os.path.abspath(__file__))):
    sys.path.insert(0, _p)
import config as C
import perception as P
import portability.combat_orientation_state as cos
from simulator import GAMES, Renderer
from softcolor import render_soft
from train_proposer import _chan
from pac_world import pac_heur

dev = cos.get_device(); HERE = os.path.dirname(os.path.abspath(__file__)); MATCH = 8.0; NS = C.NS["pacman"]


def run(n_eps=12, base=70000):
    pac_ok = pac_tot = 0; ghost_ok = ghost_tot = 0; tp = fp = 0; errs = []; det_counts = []
    for ep in range(n_eps):
        g = GAMES["pacman"](); g.reset(base + ep); rng = np.random.default_rng(base + ep); info = g.info(); Lprev = None
        for t in range(150):
            m1, Lprev = _chan(render_soft(g, Renderer), Lprev)
            kp, pres, _ = P.detect("pacman", m1, dev); det = kp[pres > 0.5]
            det_px = np.stack([(det[:, 0] + 1) / 2 * 84, (det[:, 1] + 1) / 2 * 84], -1) if len(det) else np.zeros((0, 2))
            posn, gpr = C.role_slots(info, NS, "pacman")
            gt = np.stack([(posn[:, 0] + 1) / 2 * 84, (posn[:, 1] + 1) / 2 * 84], -1)
            det_counts.append(len(det_px))
            # per-role recall: role 0 = pacman, 1..4 = ghosts
            for r in range(NS):
                if not gpr[r]:
                    continue
                hit = len(det_px) and float(np.min(np.hypot(det_px[:, 0] - gt[r, 0], det_px[:, 1] - gt[r, 1]))) < MATCH
                if r == 0:
                    pac_tot += 1; pac_ok += hit
                else:
                    ghost_tot += 1; ghost_ok += hit
            # precision (Hungarian, all present roles)
            present = gt[gpr > 0.5]
            if len(present) and len(det_px):
                D = np.hypot(present[:, None, 0] - det_px[None, :, 0], present[:, None, 1] - det_px[None, :, 1])
                ri, ci = linear_sum_assignment(D)
                for r, c in zip(ri, ci):
                    if D[r, c] <= MATCH:
                        tp += 1; errs.append(D[r, c])
                fp += len(det_px) - sum(D[r, c] <= MATCH for r, c in zip(ri, ci))
            else:
                fp += len(det_px)
            a = pac_heur(g, rng) if rng.random() > 0.4 else int(rng.choice(C.ACTIONS["pacman"]))
            info, _, done = g.step(int(a))
            if done:
                break
    L = ["# A2 — Pac-Man perceived-seed probe (proposer_pacman vs eval-only groundtruth)", "",
         f"- **GHOST recall (the movers that must become slots): {100*ghost_ok/max(ghost_tot,1):.0f}%** ({ghost_ok}/{ghost_tot})  [bar ≳70%]",
         f"- Pac-Man (effector) recall: {100*pac_ok/max(pac_tot,1):.0f}% ({pac_ok}/{pac_tot})",
         f"- precision: {100*tp/max(tp+fp,1):.0f}%  ·  median match err: {np.median(errs):.1f}px" if errs else "- no matches",
         f"- mean detections/frame: {np.mean(det_counts):.1f}", "",
         "Pellets + walls are FIELD (carried by the W3 occupancy field), not slots → excluded from recall.",
         "Go/no-go: ghost recall ≳0.7 ⇒ the ghost mover-slots can be seeded → build the controller (A3/A4)."]
    rep = "\n".join(L); print("\n" + rep)
    open(os.path.join(HERE, "PACMAN_SEED_PROBE.md"), "w").write(rep + "\n")


if __name__ == "__main__":
    run()
