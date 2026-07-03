"""
Stage-1 CHEAPEST precheck for the moving field (no model, no training — pure sim measurement).

Question (the spec's precheck): does the static brick-field ρ track a TRANSLATING occupancy with just a position
offset, or does it need a bespoke dynamic field? We answer it structurally: measure whether the Space Invaders
formation FACTORIZES as

        alien_world_pos(r,c,t) = canonical(r,c) ⊕ global_pose(t),     O(r,c,t) changes by DELETION only

If it does, the moving field is exactly Breakout's static occupancy O (same deletion-coupling machinery) PLUS a
LOW-DIM global rigid pose (fx, fy, dir) that the predictor advances — a clean motion-generalization of ρ, not a
new per-cell module. We also characterize the pose dynamics (the translate / step-down / speed-up law) to size
what the world model must predict.

Run: PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python phase4/field_precheck.py
"""
from __future__ import annotations
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2"))
from sim import GAMES
from sim.core import NOOP, FIRE, LEFT, RIGHT


def _lane(x):
    bunkers = [(22 + s * 7, 22 + (s + 3) * 7) for s in (2, 10, 18)]
    return not any(a - 3 <= x <= b + 3 for a, b in bunkers)


def dodge_policy(g):
    """the same competent policy used for the winnable-sim check — gives realistic formation depletion."""
    al = [e for e in g.info()["entities"] if e.name == "alien"]
    bombs = [e for e in g.info()["entities"] if e.name == "bomb"]
    danger = [b for b in bombs if abs(b.x - g.px) < 12 and b.y > 150]
    if danger:
        return RIGHT if danger[0].x < g.px else LEFT
    if al:
        tgt = sorted([e for e in al if _lane(e.x)], key=lambda e: -e.y)
        tx = tgt[0].x if tgt else min(a.x for a in al)
        return LEFT if g.px > tx + 3 else RIGHT if g.px < tx - 3 else (FIRE if g.bullet is None else NOOP)
    return NOOP


def canonical(g, r, c):
    """the formation's rest-frame cell position (pose-free): the model's STATIC occupancy geometry."""
    cf = g.cfg
    return np.array([cf.fx0 + c * cf.gap_x, cf.fy0 + r * cf.gap_y], np.float32)


def run(n_eps=12):
    rigid_dev = []          # |alien_pos − (canonical ⊕ pose)| over all aliens/frames — must be ~0 for rigid translation
    occ_violations = 0      # frames where an alien RE-APPEARED (O not deletion-only)
    dx_records = []         # (depletion_fraction, |Δfx| per frame on non-reversal steps) — the speed-up law
    stepdowns = []          # Δfy at reversal events — the step-down quantum
    pose_dims = []          # how many scalars actually vary = the dynamic dimensionality of the field

    for ep in range(n_eps):
        g = GAMES["space_invaders"](); g.reset(ep)
        prev_alive = g.alive.copy(); prev_fx = g.fx; prev_fy = g.fy; prev_dir = g.dir
        tot = g.cfg.rows * g.cfg.cols
        for t in range(2400):
            # 1) rigidity: every alive alien sits exactly at canonical ⊕ (fx,fy)
            pose = np.array([g.fx, g.fy], np.float32)
            for r in range(g.cfg.rows):
                for c in range(g.cfg.cols):
                    if g.alive[r, c]:
                        world = np.array(g._axy(r, c), np.float32)
                        rigid_dev.append(float(np.abs(world - (canonical(g, r, c) + pose)).max()))
            a = dodge_policy(g); g.step(int(a))
            # 2) occupancy is deletion-only (no alien resurrects)
            if (g.alive & ~prev_alive).any():
                occ_violations += 1
            # 3) pose dynamics: translate magnitude vs depletion, and step-down quantum at reversals
            n = int(prev_alive.sum())
            if g.dir == prev_dir:                                  # ordinary translate step
                dfx = abs(g.fx - prev_fx)
                if dfx > 1e-6:
                    dx_records.append((1.0 - n / tot, dfx))
            else:                                                  # reversal → step down
                stepdowns.append(g.fy - prev_fy)
            prev_alive = g.alive.copy(); prev_fx = g.fx; prev_fy = g.fy; prev_dir = g.dir
            if g.done:
                break

    rigid_dev = np.array(rigid_dev); dx = np.array(dx_records)
    print(f"\n=== MOVING-FIELD FACTORIZATION PRECHECK  ({n_eps} episodes) ===")
    print(f"rigid translation:   max |alien_pos − (canonical ⊕ pose)| = {rigid_dev.max():.4g} px "
          f"(mean {rigid_dev.mean():.4g}) over {len(rigid_dev)} alien-frames")
    print(f"occupancy deletion-only: {occ_violations} resurrection frames (must be 0)")
    # speed-up law: |Δfx| should rise linearly with depletion fraction (the formation accelerates as it thins)
    if len(dx):
        d, v = dx[:, 0], dx[:, 1]
        A = np.polyfit(d, v, 1)
        print(f"speed-up law: |Δfx| = {A[1]:.3f} + {A[0]:.3f}·depletion  "
              f"(empty {v[d<0.05].mean():.3f} → near-cleared {v[d>0.7].mean() if (d>0.7).any() else float('nan'):.3f} px/frame)")
    print(f"step-down quantum: Δfy ∈ {sorted(set(round(s,2) for s in stepdowns))} px at {len(stepdowns)} reversals")
    # the headline: dynamic dimensionality of the field
    print(f"\nFIELD DIMENSIONALITY: static occupancy O = {g.cfg.rows}×{g.cfg.cols} = {g.cfg.rows*g.cfg.cols} cells "
          f"(deletion-only) ⊕ global pose (fx, fy, dir) = 3 dynamic scalars.")
    rigid = rigid_dev.max() < 1e-3 and occ_violations == 0
    msg = ("Breakout-static O (reuse the deletion coupling) ⊕ a 3-dim global rigid pose the predictor advances. "
           "ρ generalizes by MOTION, not a bespoke per-cell field." if rigid else
           "NOT a rigid translation — needs a dynamic per-cell field.")
    print(f"\nVERDICT: {'FACTORIZES' if rigid else 'DOES NOT factorize'} — the moving field is " + msg)
    return rigid


if __name__ == "__main__":
    run()
