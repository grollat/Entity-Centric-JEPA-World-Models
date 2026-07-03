"""
Seed-robustness experiment, Stage 0 (stratified eval) + Stage 1 (score all candidates), BOTH games.
Headline metric: per-entity calibrated localization error, STRATIFIED BY TRUE ENTITY SPEED — the failure is
speed-dependent, so we bin {stationary, slow, medium, fast} and see which candidate flattens the curve at
speed→0 (the slow/still entity) WITHOUT regressing the fast (bouncing ball) bin.

Pixels-only perception (the candidate selects channels from frames+actions); TRUE state is EVAL-ONLY, used
only to (a) bin frames by speed and (b) score localization (per-axis affine calibration, Hungarian-matched
selected-channel → entity). Same code both games (portability bar).

    python -m seed_robustness.run_candidates
"""
from __future__ import annotations
import os, sys, time, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from sim import GAMES, Renderer, NOOP, FIRE, UP, DOWN
from portability.seed_candidates import SeedCandidates, CANDIDATES
from portability.recipe_pong import TRANSP
from jepa.train import get_device

BRK_TRANSP = os.path.join(_PHASE1, "jepa", "transporter.pt")
GAME_TRANSP = {"pong": TRANSP, "breakout": BRK_TRANSP}
ENT_NAMES = {"pong": ["ball", "paddle", "opponent"], "breakout": ["ball", "paddle"]}
SPEED_BINS = [("stationary", 0.0, 0.5), ("slow", 0.5, 2.0), ("medium", 2.0, 5.0), ("fast", 5.0, 1e9)]
OUT = os.path.dirname(os.path.abspath(__file__))


def episode(Cls, seed, n=200):
    g = Cls(); g.reset(seed); r = Renderer(g, 84, 84, grayscale=True)
    fb, acts, tru = [], [], []
    rng = np.random.default_rng(seed)
    for t in range(n):
        fb.append(r.render().astype(np.float32) / 255.0)
        info = g.info(); tru.append([(e.x, e.y) for e in info["entities"]])
        ball = info["entities"][0]; eff = next(e for e in info["entities"] if e.effector); vert = eff.h > eff.w
        a = int(rng.choice([NOOP, FIRE, UP, DOWN])) if rng.random() < 0.3 else (
            (DOWN if ball.y > eff.y else UP) if vert else (DOWN if ball.x > eff.x else (UP if ball.x < eff.x else FIRE)))
        g.step(a); acts.append(a)
    return np.array(fb), np.array(acts), np.array(tru), g.width, g.height


def global_calib(sc, episodes):
    """ONE per-axis affine kp-space->true-norm per game (eval-only), fit from EACH entity's true-nearest
    channel pooled — a single global transform applied to every channel, so a channel can't be per-pair
    fitted to a correlated wrong entity (the opponent-tracks-ball confound)."""
    Xx, Yx, Xy, Yy = [], [], [], []
    for fb, acts, tru, W, H in episodes:
        kp = sc.keypoints(fb); tn = np.stack([tru[:, :, 0] / W * 2 - 1, tru[:, :, 1] / H * 2 - 1], -1)
        for e in range(tn.shape[1]):
            ch = int(np.argmin([np.median(np.linalg.norm(kp[:, k] - tn[:, e], axis=1)) for k in range(sc.K)]))
            Xx += kp[:, ch, 0].tolist(); Yx += tn[:, e, 0].tolist()
            Xy += kp[:, ch, 1].tolist(); Yy += tn[:, e, 1].tolist()
    def fit(X, Y):
        A = np.vstack([X, np.ones(len(X))]).T; return np.linalg.lstsq(A, Y, rcond=None)[0]
    return fit(np.array(Xx), np.array(Yx)), fit(np.array(Xy), np.array(Yy))


def _err_px(kp_xy, true_norm, calib, W, H):
    """per-frame localization error in px after the GLOBAL calibration."""
    cx, cy = calib
    px = (cx[0] * kp_xy[:, 0] + cx[1] - true_norm[:, 0]) * W / 2
    py = (cy[0] * kp_xy[:, 1] + cy[1] - true_norm[:, 1]) * H / 2
    return np.hypot(px, py)


def _match(kp_sel, true_norm, calib, W, H):
    """Hungarian-match selected channels -> entities by RAW normalized distance (a wrong channel can't hide
    behind a per-pair fit); return per-entity per-frame px error under the global calibration."""
    n_sel, n_ent = kp_sel.shape[1], true_norm.shape[1]
    cost = np.array([[np.median(np.linalg.norm(kp_sel[:, s] - true_norm[:, e], axis=1)) for e in range(n_ent)]
                     for s in range(n_sel)])
    from scipy.optimize import linear_sum_assignment
    ri, ci = linear_sum_assignment(cost)
    err = np.full((n_ent, kp_sel.shape[0]), np.nan)
    for s, e in zip(ri, ci):
        err[e] = _err_px(kp_sel[:, s], true_norm[:, e], calib, W, H)
    return err


def run(eps=10, base=200):
    dev = get_device()
    results = {}; cost = {}
    for game in ("breakout", "pong"):
        sc = SeedCandidates(dev, GAME_TRANSP[game], num_actions=4)
        names = ENT_NAMES[game]
        results[game] = {c: {nm: {b[0]: [] for b in SPEED_BINS} for nm in names} for c in CANDIDATES}
        cost[game] = {}
        episodes = [episode(GAMES[game], base + s) for s in range(eps)]
        calib = global_calib(sc, episodes)                            # one kp->true transform (eval-only)
        for cand in CANDIDATES:
            t0 = time.time()
            for fb, acts, tru, W, H in episodes:
                chans, kp = sc.select(fb, acts, len(names), cand)
                kp_sel = kp[:, chans]                                  # (T, n_sel, 2)
                tn = np.stack([tru[:, :, 0] / W * 2 - 1, tru[:, :, 1] / H * 2 - 1], -1)
                err = _match(kp_sel, tn, calib, W, H)                 # (n_ent, T) px
                speed = np.linalg.norm(np.diff(tru, axis=0), axis=-1)  # (T-1, n_ent) px/frame true speed
                speed = np.vstack([speed[:1], speed])                 # pad to T
                for e, nm in enumerate(names):
                    for bn, lo, hi in SPEED_BINS:
                        m = (speed[:, e] >= lo) & (speed[:, e] < hi) & np.isfinite(err[e])
                        results[game][cand][nm][bn].extend(err[e][m].tolist())
            cost[game][cand] = (time.time() - t0) / max(1, eps)        # sec/episode
    # ---- reduce to medians + print ----
    table = {}
    for game in results:
        table[game] = {}
        print("=" * 92); print(f"GAME: {game}   (median px error by entity × speed-bin × candidate; cost sec/ep)")
        hdr = f"{'entity/bin':<22}" + "".join(f"{c:>9}" for c in CANDIDATES)
        print(hdr)
        for nm in ENT_NAMES[game]:
            for bn, _, _ in SPEED_BINS:
                row = []; cells = ""
                for c in CANDIDATES:
                    v = results[game][c][nm][bn]
                    med = float(np.median(v)) if v else float("nan")
                    row.append((med, len(v))); cells += f"{med:>8.1f}" + ("·" if v and len(v) >= 20 else " ")
                table[game].setdefault(nm, {})[bn] = {CANDIDATES[i]: row[i][0] for i in range(len(CANDIDATES))}
                n = max(r[1] for r in row)
                print(f"  {nm:>9} {bn:<11}(n~{n:>4})" + cells)
        print("  cost sec/ep:           " + "".join(f"{cost[game][c]:>9.2f}" for c in CANDIDATES))
    np.savez(os.path.join(OUT, "stratified_eval.npz"),
             table=json.dumps(table), cost=json.dumps({g: cost[g] for g in cost}))
    print("\nsaved seed_robustness/stratified_eval.npz")
    return table, cost


if __name__ == "__main__":
    run()
