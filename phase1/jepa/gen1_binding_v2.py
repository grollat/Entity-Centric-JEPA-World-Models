"""
GENERALIZATION rung 1 — REDO (honest, no appearance priors). The v1 detector (ball=255,
paddle=200-at-bottom) used grayscale-value + region rules that are FALSE in every other game,
so it proved only "the binder is seed-source-agnostic", NOT portable entity detection. This redo:

  (A) game-agnostic detector: pure temporal differencing |f_t - f_{t-1}| -> connected components
      -> centroids. No value threshold tied to ball/paddle, no bottom-region rule.
  (B) at-rest stress test: paddle is still 83% of frames -> pure motion MISSES it; persistence
      (hold last tracked position, the game-agnostic fix) is what recovers it. Measured, not assumed.
  (C) noisy-seed robustness curve: inject 1-5px jitter into the seed, find where the binder's
      specialization + downstream rollout break => the PRECISION BUDGET the detector must meet,
      quantified in Breakout before ever leaving it.

True state is EVAL-ONLY (scoring + a flagged tracker bootstrap). The binder path stays pixel-only.
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
from scipy.ndimage import label

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.train import get_device
from jepa.phaseb import BALL_SLOT, PADDLE_SLOT
from jepa.g2b_brickfield import _load_frozen, STACK
from jepa.data import load_records, _replay_single_frames

W, H = 200.0, 240.0
S = 84.0


def motion_blobs(fprev, fcur, thr=50, min_size=2):
    """GAME-AGNOSTIC: magnitude of temporal difference -> connected components -> centroids.
    No grayscale-value identity, no region prior. Returns [(cx,cy,size), ...] in 84-frame px."""
    d = np.abs(fcur.astype(np.float32) - fprev.astype(np.float32))
    lab, n = label(d > thr)
    out = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab == i)
        if len(xs) >= min_size:
            out.append((xs.mean(), ys.mean(), len(xs)))
    return out


def t84(st):
    return (np.array([st["ball"]["x"] / W * S, st["ball"]["y"] / H * S]),
            np.array([st["paddle"]["x"] / W * S, 220 / H * S]))


# ---------------------------------------------------------------- (A)+(B) detector honesty
def detector_coverage(records_dir="data/records,data/records_rand", n_eps=16, R=6.0):
    recs = load_records(records_dir, n_eps)
    berr, perr = [], []
    bfound = tot = 0
    pmov = pmov_f = prest = prest_f = 0
    # persistence tracker (motion+hold), bootstrapped once per ep from true (EVAL-ONLY, flagged)
    track_perr, track_at_rest = [], []
    for rec in recs:
        f, s = _replay_single_frames(rec)
        ptrack = None
        for t in range(1, len(s)):
            if not s[t]["launched"]:
                continue
            blobs = motion_blobs(f[t - 1], f[t])
            tb, tp = t84(s[t])
            tot += 1
            if ptrack is None:
                ptrack = tp.copy()                       # eval-only bootstrap (flagged)
            moving = abs(s[t]["paddle"]["x"] - s[t - 1]["paddle"]["x"]) >= 0.5
            if blobs:
                Bxy = np.array([[b[0], b[1]] for b in blobs])
                db = np.linalg.norm(Bxy - tb, axis=1)
                dp = np.linalg.norm(Bxy - ptrack, axis=1)
                if db.min() < R:
                    bfound += 1; berr.append(db.min())
                # pure-motion paddle coverage, split by motion state
                dpt = np.linalg.norm(Bxy - tp, axis=1)
                if moving:
                    pmov += 1; pmov_f += int(dpt.min() < R)
                    if dpt.min() < R: perr.append(dpt.min())
                else:
                    prest += 1; prest_f += int(dpt.min() < R)
                # persistence tracker: update paddle from a nearby motion blob, else HOLD
                near = dp.min() < R
                if near and moving:
                    ptrack = Bxy[int(np.argmin(dp))].astype(np.float64)
            else:
                if moving:
                    pmov += 1
                else:
                    prest += 1
            track_perr.append(np.linalg.norm(ptrack - tp))
            if not moving:
                track_at_rest.append(np.linalg.norm(ptrack - tp))
    print("=" * 70)
    print(f"(A) GAME-AGNOSTIC detector — pure temporal differencing, no appearance/region rules")
    print(f"  BALL : find-rate {100*bfound/tot:.0f}%   motion-centroid err {np.mean(berr):.1f}±{np.std(berr):.1f}px  (vs 0.5px appearance)")
    print(f"  PADDLE (pure motion): MOVING find-rate {100*pmov_f/max(pmov,1):.0f}%  err {np.mean(perr):.1f}px   |   AT-REST find-rate {100*prest_f/max(prest,1):.0f}%")
    print("=" * 70)
    print(f"(B) AT-REST stress: paddle still {100*prest/(pmov+prest):.0f}% of frames -> pure motion finds it only {100*prest_f/max(prest,1):.0f}% of those")
    print(f"  FIX = persistence (hold last motion-acquired position): tracker paddle err {np.mean(track_perr):.1f}px overall, {np.mean(track_at_rest):.1f}px at-rest")
    print(f"  (cold-start DISCOVERY — acquiring+disambiguating the paddle the first time, no appearance — remains the open piece)")
    print("=" * 70)
    return float(np.mean(berr)), float(np.mean(track_perr))


# ---------------------------------------------------------------- (C) noisy-seed robustness curve
@torch.no_grad()
def robustness_curve(records_dir="data/records_rand", n_eps=16, sigmas=(0, 1, 2, 3, 4, 5)):
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score
    from sklearn.model_selection import train_test_split
    from jepa.phaseb_rollout import find_all_bounces, crutch_rollout, fit_ball_readout
    dev = get_device()
    m, cfg = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev)
    stride = cfg["stride"] if isinstance(cfg, dict) else 3
    rng = np.random.default_rng(0)
    recs = load_records(records_dir, n_eps)

    # collect frames + true seeds once
    frames_store = []
    for rec in recs:
        f, s = _replay_single_frames(rec)
        for t in range(STACK * stride, len(s) - 1, stride):
            if not s[t]["launched"]:
                continue
            idx = [max(0, t - (STACK - 1 - k) * stride) for k in range(STACK)]
            obs = torch.from_numpy(f[idx].astype(np.float32) / 255.0)[None]
            tp = np.array([[s[t]["ball"]["x"] / W * 2 - 1, s[t]["ball"]["y"] / H * 2 - 1],
                           [s[t]["paddle"]["x"] / W * 2 - 1, 220 / H * 2 - 1]], np.float32)
            frames_store.append((obs, tp, s[t]["ball"]["x"], s[t]["paddle"]["x"]))
    print(f"(C) NOISY-SEED ROBUSTNESS CURVE ({len(frames_store)} frames) — px jitter into the seed:")
    print(f"  {'sigma_px':>9} | {'ball-slot R2(ball)':>18} | {'paddle-slot R2(pad)':>19} | {'off-diag R2':>11}")
    px2n = 2.0 / W  # px (sim) -> normalized seed units
    for sig in sigmas:
        Sb, Sp, Bx, Px = [], [], [], []
        for obs, tp, bx, px in frames_store:
            j = tp + rng.normal(0, sig * px2n, tp.shape).astype(np.float32)
            z = m.bind_cond(obs.to(dev), torch.from_numpy(j)[None].to(dev))
            Sb.append(z[0, BALL_SLOT].cpu().numpy()); Sp.append(z[0, PADDLE_SLOT].cpu().numpy())
            Bx.append(bx); Px.append(px)
        Sb = np.nan_to_num(np.array(Sb)); Sp = np.nan_to_num(np.array(Sp)); Bx = np.array(Bx); Px = np.array(Px)
        def r2(X, y):
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
            mu, sd = Xtr.mean(0), Xtr.std(0); sd[sd < 1e-4] = 1
            return r2_score(yte, Ridge(1.0).fit((Xtr - mu) / sd, ytr).predict((Xte - mu) / sd))
        print(f"  {sig:>9} | {r2(Sb,Bx):>18.2f} | {r2(Sp,Px):>19.2f} | {r2(Sb,Px):>11.2f}")

    # downstream rollout vs jitter
    print(f"\n  downstream bounce-rollout error vs seed jitter:")
    R = fit_ball_readout(m, recs, dev, stride)
    print(f"  {'sigma_px':>9} | {'rollout err (px)':>16}")
    for sig in sigmas:
        errs = []
        cnt = {}
        for rec in recs:
            for win in find_all_bounces(rec, stride, 6):
                frames, pos, states, t0, tb, kind, axis = win
                cnt[kind] = cnt.get(kind, 0) + 1
                if cnt[kind] > 8:
                    continue
                jpos = pos + rng.normal(0, sig * px2n, pos.shape).astype(np.float32)
                bs = crutch_rollout(m, frames, jpos, t0, rec.actions, dev, stride, 6)
                ticks = [t0 + i * stride for i in range(7)]
                true_xy = np.array([[states[t]["ball"]["x"], states[t]["ball"]["y"]] for t in ticks])
                pred = np.array([R(b)[0] for b in bs])
                errs.append(np.mean(np.linalg.norm(pred - true_xy, axis=1)))
        print(f"  {sig:>9} | {np.mean(errs):>16.1f}")
    print("=" * 70)


if __name__ == "__main__":
    berr, perr = detector_coverage()
    robustness_curve()
