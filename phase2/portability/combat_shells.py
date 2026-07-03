"""
Combat build-10 (shooting) STAGE A — give shells slots (fixed headroom, n_dynamic=4) so the model can represent
the projectile, then ask the game's real question: can it forecast a HIT? Two cheap gates before any retrain:

  A.0 PRECHECK (no model): does the engaged AIMED policy produce representative shooting data (hits actually
      happen), and does the seed with n_dynamic=4 LOCALIZE shells (a keypoint lands on a shell)? If the seed
      can't even find shells, binding them won't help.

(A.1 retrain + A.2 BFO re-probe follow only if A.0 passes.)

    python -m portability.combat_shells precheck
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from scipy import ndimage
from sim import CombatCore
from sim.combat import CombatConfig
from jepa.train import get_device

AIM_CFG = lambda: CombatConfig(opp_fire_every=18, opp_fire_cone=0.25)   # MUST match combat_episodes aim-policy config
import portability.combat_episodes as ce
from portability.combat_core import _seed, STACK, W, H

ND_SWEEP = [3, 4, 5, 6]   # how many keypoints to select (2 tanks + spares for shells); detector has K=8


def precheck(n_eps=40, base=30000):
    dev = get_device(); sd = _seed(dev)
    print(f"combat Transporter keypoint capacity K = {sd.K}  (need K≥4 for 2 tanks + ≥2 shells)")
    hits = 0; my_h = 0; opp_h = 0; fires = 0; frames_tot = 0; shellframes = 0; eps_used = 0; lens = []
    maxconc = 0; loc_nd = {nd: 0 for nd in ND_SWEEP}; loc_motion = 0
    for ep in range(n_eps):
        s = base + ep
        f, tanks, head, a, _ = ce.episode(s, decorrelate=False, policy="aim")
        if len(f) < STACK + 2:
            continue
        eps_used += 1; lens.append(len(f))
        g = CombatCore(AIM_CFG()); g.reset(s); shells_t = []
        for t in range(len(a)):
            shells_t.append([(sh["x"], sh["y"]) for sh in g.shells]); maxconc = max(maxconc, len(g.shells))
            info, _, _ = g.step(int(a[t]))
            for e in info["events"]:
                if e == "my_hit": my_h += 1; hits += 1
                elif e == "opp_hit": opp_h += 1; hits += 1
                elif e in ("my_fire", "opp_fire"): fires += 1
        fr = f.astype(np.float32) / 255.0
        sps = {nd: sd.seed_positions(fr, a, nd) for nd in ND_SWEEP}            # (T, ≤nd, 2) per requested count
        for t in range(len(f)):
            frames_tot += 1; sh = shells_t[t] if t < len(shells_t) else []
            if sh:
                shellframes += 1
                for nd in ND_SWEEP:
                    sp = sps[nd]
                    kp = [((sp[t, k, 0] + 1) / 2 * W, (sp[t, k, 1] + 1) / 2 * H) for k in range(sp.shape[1])]
                    if any(min(np.hypot(kx - x, ky - y) for x, y in sh) < 8.0 for kx, ky in kp):
                        loc_nd[nd] += 1
                # MOTION channel: small fast movers = projectiles (game-general). frame-diff at 84px → small blobs.
                if t >= 1:
                    Hf, Wf = f[t].shape
                    diff = np.abs(f[t].astype(np.int16) - f[t - 1].astype(np.int16)) > 40   # motion floor (not a value)
                    lab, nb = ndimage.label(diff)
                    if nb:
                        sizes = ndimage.sum(diff, lab, range(1, nb + 1))
                        cents = ndimage.center_of_mass(diff, lab, range(1, nb + 1))
                        cand = [(c[1] / Wf * W, c[0] / Hf * H) for c, s in zip(cents, sizes) if s <= 8]  # small blob → sim
                        if cand and any(min(np.hypot(cx - x, cy - y) for x, y in sh) < 8.0 for cx, cy in cand):
                            loc_motion += 1
    print("=" * 80)
    print("COMBAT build-10 STAGE A.0 — aimed-policy data + n_dynamic=4 seed shell localization")
    print("-" * 80)
    print(f"  episodes used: {eps_used}   mean length: {np.mean(lens):.0f}   (hit ends a round)")
    print(f"  fire events: {fires}   HITS: {hits}  (my {my_h} / opp {opp_h})   = {hits/max(eps_used,1):.2f} hits/episode")
    print(f"  frames with a shell in flight: {100*shellframes/max(frames_tot,1):.1f}%   max concurrent shells: {maxconc}")
    print("  seed localizes a shell (a keypoint within 8px of a shell), by #keypoints selected:")
    for nd in ND_SWEEP:
        print(f"     n_dynamic={nd}:  {100*loc_nd[nd]/max(shellframes,1):.1f}% of shell-frames")
    print(f"  MOTION channel (small fast movers, frame-diff): {100*loc_motion/max(shellframes,1):.1f}% of shell-frames")
    rep = hits / max(eps_used, 1) > 0.3
    localized = max(max(loc_nd.values()), loc_motion) / max(shellframes, 1) > 0.5
    print("-" * 80)
    print(f"  REPRESENTATIVE DATA (hits happen)? {'YES' if rep else 'NO — policy still too sparse'}")
    print(f"  SHELLS LOCALIZABLE by the seed? {'YES — proceed to retrain (A.1)' if localized else 'NO — seed misses shells, fix detection first'}")
    print("=" * 80)


def dataset_stats(n_eps=100, base=40000):
    """GATE 0: is the engaged dual-aim data representative? per-owner fires / hits / MISSES, shell density."""
    my_f = opp_f = my_h = opp_h = 0; shellframes = 0; frames_tot = 0; lens = []; maxconc = 0
    for ep in range(n_eps):
        s = base + ep
        f, tanks, head, a, _ = ce.episode(s, decorrelate=False, policy="aim")
        if len(f) < STACK + 2:
            continue
        lens.append(len(f)); g = CombatCore(AIM_CFG()); g.reset(s)
        for t in range(len(a)):
            frames_tot += 1
            if g.shells:
                shellframes += 1; maxconc = max(maxconc, len(g.shells))
            info, _, _ = g.step(int(a[t]))
            for e in info["events"]:
                my_f += e == "my_fire"; opp_f += e == "opp_fire"; my_h += e == "my_hit"; opp_h += e == "opp_hit"
    print("=" * 80)
    print(f"GATE 0 — engaged dual-aim dataset over {len(lens)} episodes (mean len {np.mean(lens):.0f})")
    print("-" * 80)
    print(f"  PLAYER:   fires {my_f:4d}   hits {my_h:3d}   misses {my_f-my_h:4d}   hit-rate {my_h/max(my_f,1):.0%}")
    print(f"  OPPONENT: fires {opp_f:4d}   hits {opp_h:3d}   misses {opp_f-opp_h:4d}   hit-rate {opp_h/max(opp_f,1):.0%}")
    print(f"  shells in flight: {100*shellframes/max(frames_tot,1):.0f}% of frames   max concurrent {maxconc}")
    print(f"  → both owners fire+hit+miss, dense shells: {'REPRESENTATIVE' if my_h>10 and opp_h>10 and my_f-my_h>20 and opp_f-opp_h>20 else 'thin on a class — raise n_eps / engagement'}")
    print("=" * 80)


if __name__ == "__main__":
    import sys
    dataset_stats() if (len(sys.argv) > 1 and sys.argv[1] == "stats") else precheck()
