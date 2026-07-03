"""
Stage-1 coverage close-out DIAGNOSTIC. For each game/entity, classify the COVERAGE MISSES by cause (the
channel-firing check) and measure SPURIOUS alongside — so the fix is targeted, not a blind coverage push:
  • is the missed entity MOVING (magno/motion should fire) or STILL/slow (needs parvo/appearance)?  → item (2)
  • at a miss: keypoint within tol but LOW presence (fired, filtered) vs keypoint off (>tol, precision) vs
    NO keypoint nearby (channel didn't fire at all)?
  • SPURIOUS: high-presence keypoints far from ANY entity (the false-positive side to gate WITH coverage).  item (3)
Also reports binding per-axis (item 4: the Pong paddle x is fixed → variance-weighted R² collapses; report x,y).

    python diag_coverage.py
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate1 import _load_proposer, _collect, dev, PRES_THR
import m1_opponency as m1

STILL_THR = 1.5            # |ΔL| px-change below this at the entity ⇒ "still/slow" (needs appearance channel)


def diag(eps, name, tol):
    prop_miss_still = prop_miss_move = 0
    cause = {"low_presence": 0, "off_precision": 0, "no_fire": 0}
    n_miss = cov = tot = 0; spur = sp_tot = 0
    for ep in eps:
        for t in range(1, len(ep["trues"])):
            kp = ep["det"][t]; pr = ep["pres"][t]
            hi = kp[pr > PRES_THR]                                         # high-presence detections
            # motion/chroma maps at this frame (soft M1 input stored as ep['soft'] channels: [L,RG,BY,motion])
            mot = ep["soft"][t][3] * 128.0; chr_ = (np.abs(ep["soft"][t][1] - 0.5) + np.abs(ep["soft"][t][2] - 0.5)) * 256
            for _, tx, ty in ep["trues"][t]:
                tot += 1
                d_hi = np.min(np.hypot(hi[:, 0] - tx, hi[:, 1] - ty)) if len(hi) else 1e9
                if d_hi < tol:
                    cov += 1; continue
                n_miss += 1
                # is the entity moving? sample motion at its 84px location (→ proposer input is 84px)
                ix, iy = int(np.clip(tx, 0, 83)), int(np.clip(ty, 0, 83))
                moving = mot[iy, ix] > STILL_THR
                prop_miss_move += moving; prop_miss_still += (not moving)
                d_all = np.min(np.hypot(kp[:, 0] - tx, kp[:, 1] - ty)) if len(kp) else 1e9
                d_lowpres = np.min(np.hypot(kp[pr <= PRES_THR][:, 0] - tx, kp[pr <= PRES_THR][:, 1] - ty)) if (pr <= PRES_THR).any() else 1e9
                if d_lowpres < tol:
                    cause["low_presence"] += 1
                elif d_all < 3 * tol:
                    cause["off_precision"] += 1
                else:
                    cause["no_fire"] += 1
            # spurious: high-presence kp with no true entity within tol
            for kx, ky in hi:
                sp_tot += 1
                if all(np.hypot(kx - tx, ky - ty) >= tol for _, tx, ty in ep["trues"][t]):
                    spur += 1
    print(f"  {name}: coverage {100*cov/max(tot,1):.0f}%  spurious {100*spur/max(sp_tot,1):.0f}%")
    if n_miss:
        print(f"    misses: STILL/slow {100*prop_miss_still/n_miss:.0f}%  MOVING {100*prop_miss_move/n_miss:.0f}%  "
              f"| cause: low-presence {100*cause['low_presence']/n_miss:.0f}%  off>tol {100*cause['off_precision']/n_miss:.0f}%  no-fire {100*cause['no_fire']/n_miss:.0f}%")


def run():
    print("=" * 90); print("STAGE-1 COVERAGE DIAGNOSTIC — miss causes (still vs moving; fired/filtered/off) + spurious"); print("-" * 90)
    diag(_collect("combat", 10, 50000), "combat", 8)
    diag(_collect("pong", 8, 200), "pong", 6)
    diag(_collect("breakout", 8, 300), "breakout", 6)
    print("=" * 90)


if __name__ == "__main__":
    run()
