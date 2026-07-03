"""
G2b v2.1 — make occupancy NECESSARY (decorrelated matched pairs + gating loss).

v2 failed because geometry and occupancy were confounded: the bounce was predictable
from approach geometry alone, so the predictor solved L_ball via the frozen core's
geometry-bounce and left occ_proj inert (present-bounce 0.39 < empty-ghost 0.48). The
fix is NOT the coupling form — it is to DECORRELATE: contrast a descending ball entering
a PRESENT cell (→bounce) vs an EMPTY cell at MATCHED approach geometry (→passthrough), so
occupancy is the only discriminative variable, plus an explicit gating loss.

This module: matched-pair construction + the pre-registered cheap prechecks (count +
confound check) FIRST, then precheck-0 (coupling forms A/B/C), then the v2.1 run.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.data import load_records            # noqa: E402
from jepa.g2_events import _replay_with_bricks  # noqa: E402
from jepa.g2b_brickfield import BL, BW, BTOP, BH, ROWS, COLS  # noqa: E402


def _replay_sparse(path):
    """Replay a sparse-board record (seed+actions+mask) -> (frames, states, grids)."""
    import glob
    from breakout_sim.env import BreakoutEnv
    from breakout_sim.core import BreakoutConfig
    d = np.load(path, allow_pickle=True)
    cfg = BreakoutConfig.from_dict(d["config"].item())
    env = BreakoutEnv(cfg, obs_size=84, frame_stack=1, grayscale=True, scale_obs=False)
    obs, info = env.reset(seed=int(d["seed"])); env.core.bricks = d["mask"].copy()
    f = env._frame(); env._frames.clear()
    for _ in range(env.frame_stack):
        env._frames.append(f)
    frames = [env._frame()[0]]; states = [info]; grids = [env.core.bricks.reshape(-1).astype(np.float32).copy()]
    for a in d["actions"]:
        obs, r, term, trunc, info = env.step(int(a))
        frames.append(env._frame()[0]); states.append(info)
        grids.append(env.core.bricks.reshape(-1).astype(np.float32).copy())
        if term or trunc:
            break
    return np.stack(frames).astype(np.uint8), states, np.stack(grids)


def load_replays(records_dir, sparse=False, limit=50):
    import glob
    if sparse:
        return [_replay_sparse(p) for p in sorted(glob.glob(records_dir + "/*.npz"))[:limit]]
    return [_replay_with_bricks(r) for r in load_records(records_dir, limit)]


def build_cases(replays, stride):
    """present-bounce = brick_hit EVENTS (exact cell from the event, robust to boundary
    resolution); empty-passthrough = ball crossing an EMPTY brick cell, no hit. Matched
    by geometry (cell, sub-x, vy-bin)."""
    import re
    cases = []
    pat = re.compile(r"brick_hit\((\d+),(\d+)\)")
    def dens8(grid, r, c):                              # 8-neighbor occupancy sum (excl. target)
        return int(sum(grid[rr, cc] for rr in (r - 1, r, r + 1) for cc in (c - 1, c, c + 1)
                       if 0 <= rr < ROWS and 0 <= cc < COLS and not (rr == r and cc == c)))
    for ep, (f, s, g) in enumerate(replays):
        g = g.reshape(g.shape[0], ROWS, COLS)
        T = len(s) - 1
        for t in range(stride + 1, T - stride):
            b = s[t]["ball"]; bx, by, vy = b["x"], b["y"], b["vy"]
            vybin = int(np.sign(vy)) * int(min(abs(vy), 5.9) // 1.5)
            # PRESENT-BOUNCE: brick_hit at t -> store the APPROACH tick t-1 (brick still
            # present in g[t-1]; the timing bug was reading g[t] where it's already gone).
            for e in s[t]["events"]:
                mm = pat.match(e)
                if mm:
                    r, c = int(mm.group(1)), int(mm.group(2))
                    bp = s[t - 1]["ball"]
                    subx = (bp["x"] - BL) / BW - c
                    vb = int(np.sign(bp["vy"])) * int(min(abs(bp["vy"]), 5.9) // 1.5)
                    cases.append((ep, t - 1, c, r, round(float(subx), 1), vb, 1, 1, dens8(g[t - 1], r, c)))
            # EMPTY-PASSTHROUGH: ball in an EMPTY brick cell, moving, no hit this tick
            col = int((bx - BL) / BW); row = int((by - BTOP) / BH)
            if (0 <= col < COLS and 0 <= row < ROWS and g[t, row, col] < 0.5
                    and abs(vy) > 0.1 and not any("brick_hit" in e for e in s[t]["events"])):
                subx = (bx - BL) / BW - col
                cases.append((ep, t, col, row, round(float(subx), 1), vybin, 0, 0, dens8(g[t], row, col)))
    dt = np.dtype([("ep", "i4"), ("t", "i4"), ("col", "i2"), ("row", "i2"), ("subx", "f4"),
                   ("vybin", "i2"), ("present", "i1"), ("bounced", "i1"), ("dens", "i1")])
    return np.array(cases, dtype=dt)


def matched_pairs(cases):
    """Pair present-bounce vs empty-passthrough on matched geometry (col,row,subx,vybin)."""
    from collections import defaultdict
    pres = defaultdict(list); empt = defaultdict(list)
    for i, c in enumerate(cases):
        key = (c["col"], c["row"], c["subx"], c["vybin"])
        if c["present"] and c["bounced"]:
            pres[key].append(i)
        elif (not c["present"]) and (not c["bounced"]):
            empt[key].append(i)
    pairs = []
    for key in set(pres) & set(empt):
        k = min(len(pres[key]), len(empt[key]))
        for j in range(k):
            pairs.append((pres[key][j], empt[key][j]))
    return pairs, pres, empt


def prechecks(records_dir="data/records_sparse", sparse=True, stride=3):
    from collections import Counter
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    replays = load_replays(records_dir, sparse=sparse)
    cases = build_cases(replays, stride)
    print("=" * 66)
    print(f"G2b v2.1 PRECHECKS on {'SPARSE-board' if sparse else 'natural'} data ({records_dir})")
    print("=" * 66)
    pb = cases[(cases["present"] == 1) & (cases["bounced"] == 1)]
    ep_ = cases[(cases["present"] == 0) & (cases["bounced"] == 0)]
    print(f"  into-cell cases: {len(cases)}  present-bounce {len(pb)}  empty-passthrough {len(ep_)}")
    # PER-ROW COVERAGE (the whole point of sparse boards: both classes in every row)
    print(f"  per-row coverage (present-bounce / empty-passthrough):")
    rowcov = {}
    for r in range(ROWS):
        nb = int((pb["row"] == r).sum()); npass = int((ep_["row"] == r).sum())
        rowcov[r] = (nb, npass)
        print(f"    row {r}: {nb:4d} / {npass:5d}")
    # CONFOUND CHECK on a class-balanced sample (geometry must NOT separate -> AUC ~0.5)
    k = min(len(pb), len(ep_))
    rng = np.random.default_rng(0)
    sb = pb[rng.choice(len(pb), k, replace=False)]; se = ep_[rng.choice(len(ep_), k, replace=False)]
    samp = np.concatenate([sb, se])
    X = np.stack([samp["col"], samp["row"], samp["subx"], samp["vybin"]], 1).astype(np.float64)
    y = np.concatenate([np.ones(k), np.zeros(k)])
    auc = cross_val_score(LogisticRegression(max_iter=500), X, y, cv=4, scoring="roc_auc").mean()
    # geometry-BALANCED sampling: within each (col,row,subx~,vybin) bin take equal present/empty
    from collections import defaultdict
    bins = defaultdict(lambda: [[], []])
    for i, c in enumerate(cases):
        key = (int(c["col"]), int(c["row"]), round(float(c["subx"]) * 4) / 4, int(c["vybin"]))
        if c["present"] and c["bounced"]:
            bins[key][0].append(i)
        elif (not c["present"]) and (not c["bounced"]):
            bins[key][1].append(i)
    bal = []
    for key, (pp, ee) in bins.items():
        m = min(len(pp), len(ee))
        bal += [(i, 1) for i in pp[:m]] + [(i, 0) for i in ee[:m]]
    if len(bal) > 60 and len(set(b[1] for b in bal)) == 2:
        Xb = np.stack([[cases[i]["col"], cases[i]["row"], cases[i]["subx"], cases[i]["vybin"]] for i, _ in bal]).astype(np.float64)
        yb = np.array([lab for _, lab in bal])
        aucb = cross_val_score(LogisticRegression(max_iter=500), Xb, yb, cv=4, scoring="roc_auc").mean()
    else:
        aucb = float("nan")
    print(f"  matched/geometry-balanced training index: {len(bal)} cases ({len(bal)//2}/class)")
    auc = aucb if not np.isnan(aucb) else auc
    ok = abs(auc - 0.5) < 0.07
    print(f"  CONFOUND CHECK — geometry-only AUC: raw {cross_val_score(LogisticRegression(max_iter=500), X, y, cv=4, scoring='roc_auc').mean():.3f}  geometry-balanced {aucb:.3f} (the training set)")
    print(f"   {'PASS' if ok else 'LEAKY'} — geometry {'cannot' if ok else 'CAN'} separate present-bounce "
          f"from empty-passthrough -> occupancy {'IS necessary' if ok else 'still confounded; fix data'}")
    print(f"  Gate-2 bar committed: per-case true-collision >= 0.89")
    print("=" * 66)
    os.makedirs("results", exist_ok=True)
    np.savez("results/g2b_v2.1_prechecks.npz", geom_auc=auc, rowcov=np.array([rowcov[r] for r in range(ROWS)]),
             n_present_bounce=len(pb), n_empty_pass=len(ep_))
    return cases


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prechecks", action="store_true")
    p.add_argument("--records", default="data/records_sparse")
    p.add_argument("--dense", action="store_true", help="use natural dense data instead of sparse")
    args = p.parse_args()
    prechecks(args.records, sparse=not args.dense)
