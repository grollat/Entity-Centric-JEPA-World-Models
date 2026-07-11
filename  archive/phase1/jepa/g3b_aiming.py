"""
G3b — AIMING, the necessity test. Gate 0 (this first): characterize targets by
#wall-bounces-to-reach and verify the DISCRIMINATING BAND is non-empty:
  - DIRECT targets: reachable straight-up (theta~0) -> REACTION can hit (control band)
  - BOUNCE-REQUIRED: reachable only via >=1 wall bounce -> reaction CANNOT route there (test band)
If reaction can route to every target (band empty), STOP and escalate (the G1b empty-band lesson).
Aiming is via the paddle "english": outgoing angle up to +-60deg set by where the ball hits the paddle.
"""
from __future__ import annotations
import os, sys, re
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from breakout_sim.core import BreakoutCore, BreakoutConfig, NOOP
from jepa.g2b_brickfield import BL, BW, BTOP, BH, ROWS, COLS

HITPAT = re.compile(r"brick_hit\((\d+),(\d+)\)")


def simulate_shot(cfg, mask, px, theta_deg, max_t=400):
    """Launch the ball from the paddle plane at x=px, angle theta off vertical (english).
    Return (row, col, n_wall_bounces) of the first brick hit, or None (missed)."""
    core = BreakoutCore(cfg); core.reset(0); core.bricks = mask.copy()
    core.ball_x = float(px); core.ball_y = cfg.paddle_y - cfg.ball_radius - 1.0
    sp = cfg.ball_speed; th = np.deg2rad(theta_deg)
    core.ball_vx = sp * np.sin(th); core.ball_vy = -sp * np.cos(th); core.launched = True
    wb = 0
    for _ in range(max_t):
        info, r, term, trunc = core.step(NOOP)
        for e in info["events"]:
            if "wall_bounce" in e:
                wb += 1
            mm = HITPAT.match(e)
            if mm:
                return int(mm.group(1)), int(mm.group(2)), wb
        if core.ball_y > cfg.paddle_y + 30:        # fell past the paddle plane (missed up-shot)
            return None
    return None


def gate0(seed=4242, n_boards=8):
    cfg = BreakoutConfig(endless=True, lives=1, max_steps=99999)
    rng = np.random.default_rng(seed)
    direct_total, bounce_total, reactive_hits_bounce = 0, 0, 0
    per_bounces = {0: 0, 1: 0, 2: 0, 3: 0}
    board_reports = []
    for b in range(n_boards):
        mask = (rng.random((ROWS, COLS)) < 0.30).astype(np.uint8)
        for r in range(ROWS):
            if mask[r].sum() == 0: mask[r, rng.integers(COLS)] = 1
        present = [(r, c) for r in range(ROWS) for c in range(COLS) if mask[r, c]]
        # sweep shots: paddle x across the field, english angle in [-60,60]
        best = {}                                   # (r,c) -> min wall bounces to reach
        reactive = set()                            # bricks reachable straight-up (theta~0)
        for px in np.linspace(BL + 5, BL + BW * COLS - 5, 40):
            for th in np.linspace(-58, 58, 41):
                res = simulate_shot(cfg, mask, px, th)
                if res is None: continue
                r, c, wb = res
                best[(r, c)] = min(best.get((r, c), 99), wb)
                if abs(th) <= 6:                    # near-straight = the reactive shot
                    reactive.add((r, c))
        direct = [k for k, v in best.items() if v == 0]
        bounce_req = [k for k in best if best[k] >= 1 and k not in reactive]
        for k, v in best.items():
            per_bounces[min(v, 3)] = per_bounces.get(min(v, 3), 0) + 1
        direct_total += len(direct); bounce_total += len(bounce_req)
        board_reports.append((len(present), len(best), len(direct), len(bounce_req)))
    print("=" * 64)
    print(f"G3b GATE 0 — discriminating-band precheck ({n_boards} sparse boards):")
    print(f"  reachable-brick #wall-bounce distribution: " +
          " ".join(f"{k}b:{per_bounces.get(k,0)}" for k in range(4)))
    print(f"  DIRECT targets (reachable straight-up, REACTION can hit): {direct_total}  (control band)")
    print(f"  BOUNCE-REQUIRED targets (>=1 bounce, reaction CANNOT route): {bounce_total}  (TEST band)")
    print(f"  per board (present, reachable, direct, bounce-required): {board_reports}")
    ok = bounce_total >= 10 and direct_total >= 10
    print("=" * 64)
    print(f"  GATE 0 {'PASS' if ok else 'FAIL'} — both bands non-empty: "
          f"{'aiming is discriminating, proceed' if ok else 'band empty -> escalate task (G1b lesson)'}")
    print("=" * 64)
    os.makedirs("results", exist_ok=True)
    np.savez("results/g3b_gate0.npz", per_bounces=np.array([per_bounces.get(k, 0) for k in range(4)]),
             direct=direct_total, bounce_required=bounce_total)
    return ok


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(); p.add_argument("--gate0", action="store_true"); args = p.parse_args()
    gate0()
