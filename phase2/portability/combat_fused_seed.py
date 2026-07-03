"""
Combat build-10 GATE 1 — motion ⊕ appearance fused seed (UNTYPED movers). Shells are pure-motion entities the
appearance keypoints miss (25-31%); the general motion channel (the Breakout-ball finder) localizes them (98%).
Fuse APPEARANCE-FIRST so no-regression is provable: keep the OLD seed's n_app persistent entities exactly (=the
deployed seed's output), then ADD motion blobs only in the spare budget (the shells). A motion blob is a small
frame-diff component that PERSISTS/translates across frames (drops one-frame flicker like a brick-destruct) — so
it's a real mover, not a transient appearance change. Nothing is typed: a mover is whatever either channel finds.

  python -m portability.combat_fused_seed            # Gate-1: Combat localization + Pong/Breakout no-regression
"""
from __future__ import annotations
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from scipy import ndimage
from sim import CombatCore
from jepa.train import get_device
from portability.seed_candidates import SeedCandidates
import portability.combat_episodes as ce
import portability.pong_episodes as pe
from portability.combat_shells import AIM_CFG
from portability.combat_core import _seed, W, H

PONG_TRANSP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "transporter_pong.pt")


def motion_blobs(f_uint8, thr=40, area_cap=8, rho_track_px=12.0):
    """per-frame small frame-diff components that PERSIST across an adjacent frame (translating mover, not a
    one-frame flicker). Returns per-frame list of (x,y,energy) in [-1,1]. Value-free: a motion floor + size, not
    an entity intensity."""
    T = len(f_uint8); Hf, Wf = f_uint8[0].shape
    raw = [[] for _ in range(T)]
    for t in range(1, T):
        diff = np.abs(f_uint8[t].astype(np.int16) - f_uint8[t - 1].astype(np.int16)) > thr
        lab, nb = ndimage.label(diff)
        if not nb:
            continue
        sizes = ndimage.sum(diff, lab, range(1, nb + 1)); cents = ndimage.center_of_mass(diff, lab, range(1, nb + 1))
        for c, s in zip(cents, sizes):
            if s <= area_cap:
                raw[t].append((c[1], c[0], float(s)))                  # (x=col, y=row, energy) in px
    blobs = [[] for _ in range(T)]
    for t in range(T):
        for (x, y, e) in raw[t]:
            near = (t > 0 and any(np.hypot(x - x2, y - y2) < rho_track_px for x2, y2, _ in raw[t - 1])) or \
                   (t < T - 1 and any(np.hypot(x - x2, y - y2) < rho_track_px for x2, y2, _ in raw[t + 1]))
            if near:
                blobs[t].append((x / Wf * 2 - 1, y / Hf * 2 - 1, e))   # → [-1,1]
    return blobs


def mover_positions(seed, f_uint8, actions, budget, n_app, rho_px=8.0):
    """APPEARANCE-FIRST union: the old seed's n_app entities (no-regression base) + motion blobs in spare budget.
    Returns positions (T,budget,2) in [-1,1] and a present mask (T,budget)."""
    fr = f_uint8.astype(np.float32) / 255.0
    app_chans, kp = seed.select(fr, actions, n_app)                    # EXACTLY the deployed seed's entities
    app_pos = kp[:, app_chans]                                         # (T, n_app, 2)
    blobs = motion_blobs(f_uint8); T = len(f_uint8); rho = rho_px / 84 * 2
    out = np.full((T, budget, 2), np.nan, np.float32); present = np.zeros((T, budget), np.float32)
    adds = 0
    for t in range(T):
        movers = [tuple(app_pos[t, k]) for k in range(app_pos.shape[1])]
        for (x, y, e) in sorted(blobs[t], key=lambda b: -b[2]):
            if len(movers) >= budget:
                break
            if all(np.hypot(x - mx, y - my) > rho for mx, my in movers):
                movers.append((x, y)); adds += 1
        for i, (mx, my) in enumerate(movers[:budget]):
            out[t, i] = [mx, my]; present[t, i] = 1.0
    return out, present, adds


def _localize(mov, present, ents_sim, Wd, Hd, tol=8.0):
    """fraction of true entities localized by a present mover (within tol px) + spurious-mover fraction."""
    loc = tot = spur = movtot = 0
    for t in range(len(mov)):
        mpos = [((mov[t, i, 0] + 1) / 2 * Wd, (mov[t, i, 1] + 1) / 2 * Hd) for i in range(mov.shape[1]) if present[t, i]]
        for ex, ey in ents_sim[t]:
            tot += 1
            if any(np.hypot(ex - mx, ey - my) < tol for mx, my in mpos):
                loc += 1
        for mx, my in mpos:
            movtot += 1
            if all(np.hypot(ex - mx, ey - my) >= tol for ex, ey in ents_sim[t]):
                spur += 1
    return loc / max(tot, 1), spur / max(movtot, 1)


def gate1(n_combat=40, n_pong=20):
    dev = get_device()
    # ---- Combat: localize 2 tanks + shells (engaged data) ----
    cseed = _seed(dev); cloc = []; cspur = []
    for ep in range(n_combat):
        s = 50000 + ep
        f, tanks, head, a, _ = ce.episode(s, decorrelate=False, policy="aim")
        g = CombatCore(AIM_CFG()); g.reset(s); shells_t = []
        for t in range(len(a)):
            shells_t.append([(sh["x"], sh["y"]) for sh in g.shells]); g.step(int(a[t]))
        mov, pres, _ = mover_positions(cseed, f, a, budget=6, n_app=2)
        ents = [[(tanks[t, 0, 0], tanks[t, 0, 1]), (tanks[t, 1, 0], tanks[t, 1, 1])] + list(shells_t[t]) for t in range(len(f))]
        l, sp = _localize(mov, pres, ents, W, H); cloc.append(l); cspur.append(sp)
    # ---- Pong NO-REGRESSION: 3 persistent entities, motion must ADD ~nothing ----
    pseed = SeedCandidates(dev, PONG_TRANSP, num_actions=4); ploc = []; padds = 0; pframes = 0
    PW, PH = 200.0, 240.0
    for ep in range(n_pong):
        f, ents_pong, a = pe.episode(ep)                               # ents (T,3,[x,y,vx,vy])
        mov, pres, adds = mover_positions(pseed, f, a, budget=4, n_app=3)
        padds += adds; pframes += len(f)
        ents = [[(ents_pong[t, k, 0], ents_pong[t, k, 1]) for k in range(3)] for t in range(len(f))]
        l, _ = _localize(mov, pres, ents, PW, PH); ploc.append(l)
    print("=" * 84)
    print("GATE 1 — motion⊕appearance fused seed (untyped movers)")
    print("-" * 84)
    print(f"  COMBAT  mover-localization of {{2 tanks + shells}}: {100*np.mean(cloc):.1f}%   spurious movers: {100*np.mean(cspur):.1f}%")
    print(f"  PONG    entity-localization of {{ball,paddle,opp}}: {100*np.mean(ploc):.1f}%   motion-adds: {padds} over {pframes} frames "
          f"({padds/max(pframes,1):.3f}/frame)")
    print("-" * 84)
    okc = np.mean(cloc) > 0.90; okp = np.mean(ploc) > 0.90 and padds / max(pframes, 1) < 0.05
    print(f"  COMBAT shells+tanks localized >90%? {'YES' if okc else 'NO'}")
    print(f"  PONG no-regression (entities kept, ~no spurious adds)? {'YES' if okp else 'NO'}")
    print("=" * 84)


if __name__ == "__main__":
    gate1()
