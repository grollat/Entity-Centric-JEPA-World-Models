"""
V2 presence cell — the last variable-count INTEGRITY check (closes Combat). Spawn/despawn is the births/deaths
mechanism: as shells spawn (FIRE) the per-slot `present` mask flips absent→present. The question the build cares
about: does a shell APPEARING perturb the surviving TANKS' attributes — i.e. is the e_∅ masking clean END-TO-END?
Two architectural guarantees we then confirm empirically:
  • R1 local binder read — each present slot's z is a bilinear read at ITS OWN position, independent of other
    slots' presence ⇒ a spawning shell CANNOT corrupt a tank's bound continuant attributes (position/orientation).
  • Gate-2 verified the PREDICTOR masking EXACTLY (absent-slot increment 0.0; present slots unaffected by an
    absent slot's content).
Here we measure it in a REAL spawn stream with the REAL associator-derived present mask:
  (A) tank position + orientation DECODE ERROR at shell-spawn-adjacent frames vs matched baseline frames — clean
      iff no spike (ratio ≈ 1).  (B) the present-count rises by ~1 at spawn (the birth fires) and the new shell is
      bound (Gate-2 R²+0.97).  (C) presence is decodable: present vs e_∅ slot separable from z (sanity).

    python v2_presence.py
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_P1 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase1")
_P2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2")
sys.path.insert(0, _P1); sys.path.insert(0, _P2)
from sklearn.linear_model import Ridge
from sim import GAMES, Renderer
from sim.combat import CombatCore, CombatConfig
from softcolor import render_soft
from proposer import Proposer
from associator import Associator
from train_proposer import _chan
from foveal import FovealPose
from portability.combat_vc_ori import _model as combat_model, CKPT as COMBAT_CKPT
from portability.combat_vc import NS
import portability.combat_episodes as ce
from gate1 import dev
STACK, STRIDE = 4, 3; W, H = 200.0, 240.0; HIRES = 168; HERE = os.path.dirname(os.path.abspath(__file__))
POSE = FovealPose(R=16.0, res=HIRES)


def _load():
    prop = Proposer(K=8, C=128, in_ch=4).to(dev); prop.load_state_dict(torch.load(HERE + "/proposer.pt", map_location=dev)["model"]); prop.eval()
    assoc = Associator(K=8, e_dim=16).to(dev); assoc.load_state_dict(torch.load(HERE + "/associator.pt", map_location=dev)["model"]); assoc.eval()
    vc = combat_model(dev); vc.load_state_dict(torch.load(COMBAT_CKPT, map_location=dev)["model"]); vc.eval()
    return prop, assoc, vc


PI_THR = 0.5                                                           # proposer presence-logit threshold (clean split)


@torch.no_grad()
def _bind(vc, gray, t, pos7, pr7):
    stk = np.stack([gray[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
    return vc.bind_cond(torch.from_numpy(stk).float()[None].to(dev), torch.from_numpy(np.clip(pos7, -1, 1)[None]).float().to(dev),
                        present=torch.from_numpy(pr7[None]).float().to(dev))[0].cpu().numpy()


@torch.no_grad()
def _run_ep(prop, assoc, vc, soft, gray):
    """→ track (T,NS,2)-norm, present (T,NS) from the proposer π logit threaded through the assignment, Z bound
    with that REAL mask (so e_∅ masking is actually exercised)."""
    kp, pres, e, _ = prop.detect(torch.from_numpy(soft).to(dev))
    presn = pres.cpu().numpy()
    slots = assoc.init_slots(kp[0:1], e[0:1])
    M0 = min(kp.shape[1], assoc.K); pres0 = np.zeros(assoc.K, np.float32); pres0[:M0] = (presn[0, :M0] > PI_THR)
    track = [slots["pos"][0].cpu().numpy()]; present = [pres0]
    for t in range(1, len(soft)):
        A, slots = assoc.step(slots, kp[t:t + 1], e[t:t + 1], hard=True)
        col = A[0].argmax(-1).cpu().numpy()                            # each slot's assigned detection
        track.append(slots["pos"][0].cpu().numpy()); present.append((presn[t, col] > PI_THR).astype(np.float32))
    track = np.array(track); present = np.array(present); Z = []
    for t in range(len(soft)):
        Z.append(_bind(vc, gray, t, track[t][:NS], present[t][:NS]))
    return track[:, :NS], present[:, :NS], np.array(Z)


@torch.no_grad()
def run(n_eps=40, base=31000):
    prop, assoc, vc = _load()
    # pass 1: fit tank position readout (z→xy) on present tank slots
    EP = []
    Zfit = []; Pfit = []
    for ep in range(n_eps):
        f, tanks, head, a, shells = ce.episode(base + ep, policy="aim")
        if len(f) < STACK + 8:
            continue
        g = CombatCore(CombatConfig(opp_independent=True)); g.reset(base + ep)
        soft = []; grayhi = []; Lprev = None
        for t in range(len(a)):
            rgb = render_soft(g, Renderer); ch, Lprev = _chan(rgb, Lprev); soft.append(ch)
            grayhi.append(Renderer(g, HIRES, HIRES, grayscale=True).render().astype(np.float32) / 255.0)
            g.step(int(a[t]))
        soft = np.array(soft, np.float32); grayhi = np.array(grayhi, np.float32); gray = f.astype(np.float32) / 255.0
        track, present, Z = _run_ep(prop, assoc, vc, soft, gray)
        EP.append((track, present, Z, tanks, head, shells, grayhi, gray, len(f)))
        for t in range(STACK, min(len(f), len(track)) - 1):
            spx = (track[t] + 1) / 2 * np.array([W, H])
            for e2 in range(2):
                s = int(np.argmin(np.hypot(spx[:, 0] - tanks[t, e2, 0], spx[:, 1] - tanks[t, e2, 1])))
                if np.hypot(spx[s, 0] - tanks[t, e2, 0], spx[s, 1] - tanks[t, e2, 1]) < 12:
                    Zfit.append(Z[t, s]); Pfit.append(tanks[t, e2])
    pos_dec = Ridge(10.).fit(np.array(Zfit), np.array(Pfit))
    # pass 2: tank pos+ori error at spawn-adjacent vs baseline frames; present-count rise at spawn
    err_sp = []; err_bl = []; oerr_sp = []; oerr_bl = []; pcount = []; loc_delta = []; sh_cap = []
    for (track, present, Z, tanks, head, shells, grayhi, gray, T) in EP:
        spawn = set(t for t in range(1, T) if len(shells[t]) > len(shells[t - 1]))
        for t in range(STACK, min(T, len(track)) - 1):
            spx = (track[t] + 1) / 2 * np.array([W, H])
            adj = any((t + d) in spawn for d in (-1, 0, 1))
            for e2 in range(2):
                s = int(np.argmin(np.hypot(spx[:, 0] - tanks[t, e2, 0], spx[:, 1] - tanks[t, e2, 1])))
                if np.hypot(spx[s, 0] - tanks[t, e2, 0], spx[s, 1] - tanks[t, e2, 1]) > 12:
                    continue
                perr = np.hypot(*(pos_dec.predict(Z[t, s][None])[0] - tanks[t, e2]))
                o, valid, _ = POSE.read(grayhi[t], track[t, s:s + 1])
                oerr = None
                if valid[0]:
                    d = (np.arctan2(o[0, 1], o[0, 0]) - head[t, e2] + np.pi) % (2 * np.pi) - np.pi
                    oerr = abs(np.degrees(d))
                (err_sp if adj else err_bl).append(perr)
                if oerr is not None:
                    (oerr_sp if adj else oerr_bl).append(oerr)
            pcount.append(present[t].sum())
            # birth fires: is each TRUE shell captured by a PRESENT slot? (the births mechanism allocating to shells)
            spx_all = (track[t] + 1) / 2 * np.array([W, H])
            for sh in shells[t]:
                near = np.hypot(spx_all[:, 0] - sh[0], spx_all[:, 1] - sh[1])
                sh_cap.append(float(((near < 10) & (present[t] > 0.5)).any()))
            # binder-locality (R1): toggle a present SHELL slot off → does a tank's bound z move? (should be ~0)
            if len(shells[t]) > 0 and t >= STACK:
                spx = (track[t] + 1) / 2 * np.array([W, H])
                tank_s = [int(np.argmin(np.hypot(spx[:, 0] - tanks[t, e2, 0], spx[:, 1] - tanks[t, e2, 1]))) for e2 in range(2)]
                sh = shells[t][0]
                ss = int(np.argmin(np.hypot(spx[:, 0] - sh[0], spx[:, 1] - sh[1])))
                if present[t, ss] > 0.5 and ss not in tank_s and np.hypot(spx[ss, 0] - sh[0], spx[ss, 1] - sh[1]) < 12:
                    pr0 = present[t][:NS].copy(); pr1 = pr0.copy(); pr1[ss] = 0.0
                    z0 = _bind(vc, gray, t, track[t][:NS], pr0); z1 = _bind(vc, gray, t, track[t][:NS], pr1)
                    loc_delta.append(np.mean([np.linalg.norm(z0[s] - z1[s]) for s in tank_s]))
    print("=" * 84); print("V2 presence cell — variable-count births/deaths integrity (closes Combat)"); print("-" * 84)
    print(f"  (A) tank POSITION decode error:    spawn-adjacent {np.mean(err_sp):.1f}px  vs  baseline {np.mean(err_bl):.1f}px"
          f"   (ratio {np.mean(err_sp)/max(np.mean(err_bl),1e-6):.2f} — clean ≈1)")
    print(f"      tank ORIENTATION error:        spawn-adjacent {np.mean(oerr_sp):.1f}°   vs  baseline {np.mean(oerr_bl):.1f}°"
          f"    (ratio {np.mean(oerr_sp)/max(np.mean(oerr_bl),1e-6):.2f})")
    print(f"  (B) births fire — true shells CAPTURED by a present slot: {100*np.mean(sh_cap):.0f}%  ({len(sh_cap)} shell-frames);"
          f"  mean present {np.mean(pcount):.1f}/{NS} (non-degenerate)")
    print(f"  (C) binder-locality (R1): toggle a present shell slot OFF → tank z moves {np.mean(loc_delta) if loc_delta else float('nan'):.4f}"
          f"  (≈0 ⇒ births/deaths CANNOT corrupt a tank's bound attributes; {len(loc_delta)} toggles)")
    print(f"      new shell bound: Gate-2 shell R²+0.97 (cited); Gate-2 predictor masking exact (absent-slot increment 0.0).")
    print("=" * 84)


if __name__ == "__main__":
    run()
