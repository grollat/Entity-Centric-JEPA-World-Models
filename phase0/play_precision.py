"""
CAN THE PHASE-0 FRONT-END FIRE? The latent planner spun because the OLD pipeline gave ~19px positions
(→15–30° aim error ≫ ~9° firing tolerance; precision decomposition pinned it on the DETECTOR, 21.7px). Phase 0
built a better detector (learned proposer+associator + M2 pose). Measure, end-to-end on aim episodes, the actual
px error of the tracked player/enemy positions and the heading error — and what fraction of frames clear the
firing tolerance. Cheap-first: this decides whether wiring the Phase-0 front-end into the planner is worth it.

    python play_precision.py
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_P1 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase1")
_P2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2")
sys.path.insert(0, _P1); sys.path.insert(0, _P2)
from sim import Renderer
from sim.combat import CombatCore, CombatConfig
from softcolor import render_soft
from proposer import Proposer
from associator import Associator
from train_proposer import _chan
from foveal import FovealPose
import portability.combat_episodes as ce
from gate1 import dev
STACK, STRIDE = 4, 3; W, H = 200.0, 240.0; HIRES = 168; HERE = os.path.dirname(os.path.abspath(__file__))
POSE = FovealPose(R=16.0, res=HIRES)
PX_TOL = 12.0      # position error that keeps aim error under ~9° at typical 50–100px duel range
DEG_TOL = 9.0      # firing cone tolerance


def _load():
    prop = Proposer(K=8, C=128, in_ch=4).to(dev); prop.load_state_dict(torch.load(HERE + "/proposer.pt", map_location=dev)["model"]); prop.eval()
    assoc = Associator(K=8, e_dim=16).to(dev); assoc.load_state_dict(torch.load(HERE + "/associator.pt", map_location=dev)["model"]); assoc.eval()
    return prop, assoc


@torch.no_grad()
def run(n_eps=40, base=33000):
    prop, assoc = _load()
    pe_p, pe_e, pe_e_rg, he, nd_e = [], [], [], [], []                   # +nd_e = nearest RAW detection to enemy
    nd_e_still, nd_e_move = [], []                                        # split by enemy speed (R5 hypothesis)
    ready = 0; ready_rg = 0; tot = 0
    for ep in range(n_eps):
        f, tanks, head, a, shells = ce.episode(base + ep, policy="aim")
        if len(f) < STACK + 6:
            continue
        g = CombatCore(CombatConfig(opp_fire_every=18, opp_fire_cone=0.25)); g.reset(base + ep)   # MATCH ce.episode(aim)
        soft = []; grayhi = []; Lprev = None
        for t in range(len(a)):
            rgb = render_soft(g, Renderer); ch, Lprev = _chan(rgb, Lprev); soft.append(ch)
            grayhi.append(Renderer(g, HIRES, HIRES, grayscale=True).render().astype(np.float32) / 255.0)
            g.step(int(a[t]))
        soft = np.array(soft, np.float32); grayhi = np.array(grayhi, np.float32)
        kp, pres, e, _ = prop.detect(torch.from_numpy(soft).to(dev))
        slots = assoc.init_slots(kp[0:1], e[0:1]); track = [slots["pos"][0].cpu().numpy()]
        for t in range(1, len(kp)):
            _, slots = assoc.step(slots, kp[t:t + 1], e[t:t + 1], hard=True); track.append(slots["pos"][0].cpu().numpy())
        track = np.array(track); kpx_all = (kp.cpu().numpy() + 1) / 2 * np.array([W, H])   # (T,K,2) raw detections
        for t in range(STACK, min(len(f), len(track)) - 1):
            spx = (track[t] + 1) / 2 * np.array([W, H])
            dk = kpx_all[t]                                              # raw proposer detections this frame
            nde = float(np.min(np.hypot(dk[:, 0] - tanks[t, 1, 0], dk[:, 1] - tanks[t, 1, 1])))   # nearest detection to enemy
            nd_e.append(nde)
            espeed = np.hypot(*(tanks[t, 1] - tanks[t - 1, 1]))
            (nd_e_still if espeed < 1.0 else nd_e_move).append(nde)
            sp = int(np.argmin(np.hypot(spx[:, 0] - tanks[t, 0, 0], spx[:, 1] - tanks[t, 0, 1])))
            se = int(np.argmin(np.hypot(spx[:, 0] - tanks[t, 1, 0], spx[:, 1] - tanks[t, 1, 1])))
            ep_p = np.hypot(spx[sp, 0] - tanks[t, 0, 0], spx[sp, 1] - tanks[t, 0, 1])
            ep_e = np.hypot(spx[se, 0] - tanks[t, 1, 0], spx[se, 1] - tanks[t, 1, 1])
            o, valid, _ = POSE.read(grayhi[t], track[t, sp:sp + 1])
            # REFINE the enemy position with the M2 region-grow centroid (intensity-based → finds a stationary tank)
            _, ev, ectr = POSE.read(grayhi[t], track[t, se:se + 1])
            epx = (ectr[0] + 1) / 2 * np.array([W, H])
            ep_e_rg = np.hypot(epx[0] - tanks[t, 1, 0], epx[1] - tanks[t, 1, 1]) if ev[0] else ep_e
            hd = None
            if valid[0]:
                d = (np.arctan2(o[0, 1], o[0, 0]) - head[t, 0] + np.pi) % (2 * np.pi) - np.pi; hd = abs(np.degrees(d))
            pe_p.append(ep_p); pe_e.append(ep_e); pe_e_rg.append(ep_e_rg)
            if hd is not None:
                he.append(hd)
            tot += 1
            if ep_p < PX_TOL and ep_e < PX_TOL and hd is not None and hd < DEG_TOL:
                ready += 1
            if ep_p < PX_TOL and ep_e_rg < PX_TOL and hd is not None and hd < DEG_TOL:
                ready_rg += 1
    print("=" * 80); print(f"PHASE-0 FRONT-END combat precision (end-to-end, {tot} frames)"); print("-" * 80)
    print(f"  player position err:  median {np.median(pe_p):.1f}px   mean {np.mean(pe_p):.1f}px")
    print(f"  enemy  position err:  median {np.median(pe_e):.1f}px (assoc track)  →  {np.median(pe_e_rg):.1f}px (region-grow)")
    print(f"  enemy  NEAREST raw detection: median {np.median(nd_e):.1f}px   (isolates DETECTION vs TRACKING)")
    print(f"      by enemy motion:  STILL {np.median(nd_e_still):.1f}px ({len(nd_e_still)} fr)  vs  MOVING {np.median(nd_e_move):.1f}px ({len(nd_e_move)} fr)")
    print(f"      → if raw-detection ≪ track err: proposer SEES the enemy but the associator drifts (tracking fix);")
    print(f"        if raw-detection also large: the proposer MISSES the still/aiming enemy (detection fix, R5)")
    print(f"  heading err (M2 pose): median {np.median(he):.1f}°    mean {np.mean(he):.1f}°")
    print("-" * 80)
    print(f"  vs OLD pipeline: detector 21.7px / VC-decode ~19px / heading-axis read failed")
    print(f"  FIRING-READY frames (px<{PX_TOL:.0f} AND heading<{DEG_TOL:.0f}°):  raw {100*ready/max(tot,1):.0f}%  →  region-grow {100*ready_rg/max(tot,1):.0f}%")
    print("=" * 80)


if __name__ == "__main__":
    run()
