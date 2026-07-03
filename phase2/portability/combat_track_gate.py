"""
Combat build-10 GATE 1 (track-level) — motion-primary tracker (FusedTrackerSeed, build-1) on the engaged data.
Per-frame detection drops tanks ~35% (rotating-in-place → no motion; appearance chases bright shells), but the
tracker's CV-predict + COAST is built to bridge exactly the rotating-still gap, and its consistency gate rejects
a shell-chasing appearance keypoint for a tank track. So score at TRACK level (after coasting), not per-frame,
with capacity bumped for shells. Question: are the 2 tanks (coasted) AND the shells covered by a track?

    python -m portability.combat_track_gate
"""
from __future__ import annotations
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from jepa.train import get_device
from sim import CombatCore
import portability.combat_episodes as ce
from portability.combat_shells import AIM_CFG
from portability.fused_seed import FusedTrackerSeed

TRANSP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "transporter_combat.pt")
W, H = 200.0, 240.0


def gate(n_eps=15, base=50000, max_tracks=7):
    dev = get_device()
    seed = FusedTrackerSeed(dev, TRANSP, num_actions=6, max_tracks=max_tracks)
    tl = tt = sl = st = 0; trk_tot = 0; spur = 0
    for ep in range(n_eps):
        s = base + ep
        f, tanks, head, a, _ = ce.episode(s, decorrelate=False, policy="aim")
        if len(f) < 25:
            continue
        g = CombatCore(AIM_CFG()); g.reset(s); sh_t = []
        for t in range(len(a)):
            sh_t.append([(q["x"], q["y"]) for q in g.shells]); g.step(int(a[t]))
        per_frame = seed.tracks(f)                                            # per-frame [(id,pos84,age,hits,moved)]
        for t in range(len(f)):
            trk = [(p[0] / 84 * W, p[1] / 84 * H) for (_id, p, age, hits, _m) in per_frame[t] if hits >= 2]
            for e in range(2):                                               # tanks (coast-bridged)
                tt += 1; tl += any(np.hypot(tanks[t, e, 0] - x, tanks[t, e, 1] - y) < 12 for x, y in trk)
            for sx, sy in (sh_t[t] if t < len(sh_t) else []):                 # shells
                st += 1; sl += any(np.hypot(sx - x, sy - y) < 6 for x, y in trk)
            ents = [(tanks[t, 0, 0], tanks[t, 0, 1]), (tanks[t, 1, 0], tanks[t, 1, 1])] + list(sh_t[t] if t < len(sh_t) else [])
            for x, y in trk:
                trk_tot += 1
                spur += all(np.hypot(ex - x, ey - y) >= 12 for ex, ey in ents)
    print("=" * 80)
    print(f"GATE 1 track-level — FusedTrackerSeed (motion-primary + coast), max_tracks={max_tracks}, {n_eps} eps")
    print("-" * 80)
    print(f"  TANK  track-localization @12px (coast-bridged): {100*tl/max(tt,1):.1f}%")
    print(f"  SHELL track-localization @6px:                  {100*sl/max(st,1):.1f}%")
    print(f"  spurious tracks (near no entity):               {100*spur/max(trk_tot,1):.1f}%")
    print("-" * 80)
    ok = tl / max(tt, 1) > 0.85 and sl / max(st, 1) > 0.85
    print(f"  tanks AND shells tracked >85%? {'YES → proceed to Gate 2 (binding)' if ok else 'NO — tracker tuning needed'}")
    print("=" * 80)


if __name__ == "__main__":
    gate()
