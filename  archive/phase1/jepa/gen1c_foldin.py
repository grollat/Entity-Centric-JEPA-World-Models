"""
GEN1c stages 2-5 runner: fold the pixels-only TransporterSeed into the live stack and re-run the
rung-1 gates (specialization + budget), de-privilege the readouts, and confirm no-regression +
closed loop. Frozen modules throughout — this swaps INPUTS only. True state appears ONLY in the
eval/scoring lines (clearly the allowed item-6 probes).
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.train import get_device
from jepa.phaseb import BALL_SLOT, PADDLE_SLOT
from jepa.g2b_brickfield import _load_frozen, STACK
from jepa.data import load_records, _replay_single_frames
from jepa.transporter_seed import TransporterSeed

W, H, S = 200.0, 240.0, 84.0
STRIDE = 3


def _assemble(ts, frames, actions):
    """compute kp + identity + motion-blob + calibration ONCE; return raw ball/paddle norm tracks."""
    kp = ts.keypoints(frames)
    ball_ch, paddle_ch, _, _ = ts.assign_identity(kp, actions)
    kp_ball_px = (kp[:, ball_ch] + 1) / 2 * S
    blob = ts.motion_ball_track(frames, kp_ball_px)
    cal = ts._calib(kp[:, ball_ch], blob)
    capp = lambda xy: np.stack([cal[a, 0] * xy[:, a] + cal[a, 1] for a in range(2)], -1)
    ball_A = capp(kp[:, ball_ch]); ball_B = blob / S * 2 - 1; paddle = capp(kp[:, paddle_ch])
    return dict(A=(ball_A, paddle), B=(ball_B, paddle))


def _ema(arr, a):
    if a <= 0:
        return arr
    o = arr.copy()
    for t in range(1, len(o)):
        o[t] = a * o[t - 1] + (1 - a) * o[t]
    return o


def stage3(records_dir="data/records_rand", n_eps=18, configs=("A", "B", "B+ema")):
    dev = get_device()
    m, cfg = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev)
    ts = TransporterSeed(dev)
    store = {c: dict(zb=[], zp=[], bx=[], px=[], grp=[], eb=[], ep=[]) for c in configs}
    for ei, rec in enumerate(load_records(records_dir, n_eps)):
        f, s = _replay_single_frames(rec); acts = np.array(rec.actions)
        fr = f.astype(np.float32) / 255.0
        raw = _assemble(ts, fr, acts)
        seeds = {}
        for c in configs:
            base = "A" if c.startswith("A") else "B"; em = 0.6 if "ema" in c else 0.0
            ball, pad = raw[base]
            seeds[c] = np.stack([_ema(ball, em), _ema(pad, em)], 1)        # (T,2,2)
        for t in range(STACK * STRIDE, len(s) - 1, STRIDE):
            if not s[t]["launched"] or t >= len(fr):
                continue
            idx = [max(0, t - (STACK - 1 - k) * STRIDE) for k in range(STACK)]
            obs = torch.from_numpy(fr[idx])[None].to(dev)
            tb = np.array([s[t]["ball"]["x"], s[t]["ball"]["y"]]); tp = s[t]["paddle"]["x"]
            for c in configs:
                z = m.bind_cond(obs, torch.from_numpy(seeds[c][t].astype(np.float32))[None].to(dev))[0]
                d = store[c]
                d["zb"].append(z[BALL_SLOT].cpu().numpy()); d["zp"].append(z[PADDLE_SLOT].cpu().numpy())
                d["bx"].append(tb[0]); d["px"].append(tp); d["grp"].append(ei)
                # seed error vs true (EVAL-ONLY scoring)
                sb = seeds[c][t, 0]; sp = seeds[c][t, 1]
                d["eb"].append(np.hypot((sb[0] + 1) / 2 * W - tb[0], (sb[1] + 1) / 2 * H - tb[1]))
                d["ep"].append(abs((sp[0] + 1) / 2 * W - tp))

    def r2(X, y, g):
        X = np.nan_to_num(np.clip(np.array(X), -50, 50)); y = np.array(y); g = np.array(g)
        tr, te = next(GroupShuffleSplit(1, test_size=0.3, random_state=0).split(X, groups=g))
        mu, sd = X[tr].mean(0), X[tr].std(0); sd[sd < 1e-4] = 1
        return r2_score(y[te], Ridge(1.0).fit((X[tr] - mu) / sd, y[tr]).predict((X[te] - mu) / sd))

    print("=" * 74)
    print(f"STAGE 3 — specialization under pixels-only TransporterSeed ({len(store[configs[0]]['bx'])} frames)")
    print(f"  bars: ball-slot R²(ball) ≥ 0.98 · paddle-slot R²(pad) ≥ 0.95 · off-diag ≤ 0.10")
    print(f"  {'config':<8}{'seed err b/p':>14}{'ball-slot[ball/pad]':>24}{'pad-slot[pad/ball]':>22}{'':>8}")
    results = {}
    for c in configs:
        d = store[c]
        bb = r2(d["zb"], d["bx"], d["grp"]); bp = r2(d["zb"], d["px"], d["grp"])
        pp = r2(d["zp"], d["px"], d["grp"]); pb = r2(d["zp"], d["bx"], d["grp"])
        ok = bb >= 0.98 and pp >= 0.95 and bp <= 0.10 and pb <= 0.10
        results[c] = dict(bb=bb, bp=bp, pp=pp, pb=pb, eb=float(np.mean(d["eb"])), ep=float(np.mean(d["ep"])), ok=ok)
        print(f"  {c:<8}{np.mean(d['eb']):>6.1f}/{np.mean(d['ep']):<6.1f}{'':>1}"
              f"{bb:>13.2f} /{bp:>6.2f}{pp:>14.2f} /{pb:>6.2f}{'   ✓PASS' if ok else '   ✗':>8}")
    # pick: passes bars -> lowest seed err (proxy for stage-3 cost) -> simplest
    passers = [c for c in configs if results[c]["ok"]]
    pick = min(passers, key=lambda c: results[c]["eb"] + results[c]["ep"]) if passers else None
    print(f"  -> chosen config: {pick if pick else 'NONE PASS'}")
    print("=" * 74)
    np.savez("results/gen1c_stage3.npz", results=results, pick=pick)
    return pick, results


def _seed_for(ts, frames, actions, config):
    raw = _assemble(ts, frames, actions)
    base = "A" if config.startswith("A") else "B"; em = 0.6 if "ema" in config else 0.0
    ball, pad = raw[base]
    return np.stack([_ema(ball, em), _ema(pad, em)], 1).astype(np.float32)   # (T,2,2)


@torch.no_grad()
def stage4_budget(records_dir="data/records,data/records_rand", n_eps=20, config="B", K=6, per_type=8):
    """rung-1 Stage-4: bounce-rollout error seeding end-to-end from the pixels-only seed (NOT synthetic
    jitter). Bar: ≤16.5px; must beat constant-velocity on ≥7/8 bounce geometries."""
    from jepa.phaseb_rollout import find_all_bounces, crutch_rollout, fit_ball_readout
    dev = get_device()
    m, cfg = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev)
    ts = TransporterSeed(dev)
    Rball = fit_ball_readout(m, load_records("data/records,data/records_rand", 20), dev, STRIDE)   # decoder for scoring
    geo = {}; allerr = []
    for rec in load_records(records_dir, n_eps):
        wins = find_all_bounces(rec, STRIDE, K)
        if not wins:
            continue
        frames = wins[0][0]; fr = frames.astype(np.float32) / 255.0
        seed = _seed_for(ts, fr, np.array(rec.actions), config)
        cnt = {}
        for frames, pos, states, t0, tb, kind, axis in wins:
            key = (kind, axis); cnt[key] = cnt.get(key, 0) + 1
            if cnt[key] > per_type or t0 + (K) * STRIDE >= len(seed):
                continue
            bs = crutch_rollout(m, frames, seed, t0, rec.actions, dev, STRIDE, K)   # seed from PIXELS
            ticks = [t0 + i * STRIDE for i in range(K + 1)]
            true_xy = np.array([[states[t]["ball"]["x"], states[t]["ball"]["y"]] for t in ticks])
            pred = np.array([Rball(b)[0] for b in bs])
            v0 = np.array([states[t0]["ball"]["vx"], states[t0]["ball"]["vy"]])
            cv = np.array([true_xy[0] + v0 * (i * STRIDE) for i in range(K + 1)])
            e = np.mean(np.linalg.norm(pred - true_xy, axis=1)); ecv = np.mean(np.linalg.norm(cv - true_xy, axis=1))
            geo.setdefault(key, []).append((e, ecv)); allerr.append(e)
    print("=" * 74)
    print(f"STAGE 4 (budget) — bounce rollout from pixels-only seed (config {config}, {len(allerr)} rollouts)")
    won = 0
    for key, v in sorted(geo.items()):
        v = np.array(v); win = v[:, 0].mean() < v[:, 1].mean(); won += win
        print(f"   {str(key):<18} model {v[:,0].mean():5.1f}px  vs  const-vel {v[:,1].mean():5.1f}px  {'✓' if win else '✗'}")
    me = float(np.mean(allerr))
    ok = me <= 16.5 and won >= 7
    print(f"  POOLED rollout err {me:.1f}px (bar ≤16.5) · beats-CV {won}/{len(geo)} geometries (bar ≥7)  -> {'PASS' if ok else 'CHECK'}")
    print("=" * 74)
    np.savez("results/gen1c_stage4.npz", pooled=me, beats_cv=won, n_geo=len(geo), config=config)
    return me, ok


@torch.no_grad()
def fit_ball_readout_pixels(m, ts, dev, stride=STRIDE, records_dir="data/records,data/records_rand", n=20, cap=8000):
    """pixels-only slot->ball-position readout: bind from TransporterSeed, regress on its decoded
    positions (pseudo-labels). Drop-in for phaseb_rollout.fit_ball_readout (lambda z -> (x,y))."""
    Z, Y = [], []
    for rec in load_records(records_dir, n):
        f, s = _replay_single_frames(rec); acts = np.array(rec.actions); fr = f.astype(np.float32) / 255.0
        seed = _seed_for(ts, fr, acts, "B")
        for t in range(STACK * stride, len(s) - 1, stride):
            if not s[t]["launched"] or t >= len(fr):
                continue
            idx = [max(0, t - (STACK - 1 - k) * stride) for k in range(STACK)]
            obs = torch.from_numpy(fr[idx])[None].to(dev)
            z = m.bind_cond(obs, torch.from_numpy(seed[t])[None].to(dev))[0, BALL_SLOT].cpu().numpy()
            Z.append(z); Y.append([(seed[t, 0, 0] + 1) / 2 * W, (seed[t, 0, 1] + 1) / 2 * H])
        if len(Z) >= cap:
            break
    Z = np.clip(np.nan_to_num(np.array(Z, np.float64)), -50, 50); Y = np.array(Y)
    mu, sd = Z.mean(0), Z.std(0); sd[sd < 1e-4] = 1
    lin = Ridge(1.0).fit((Z - mu) / sd, Y)
    return lambda z: np.clip(lin.predict((np.clip(np.nan_to_num(z.astype(np.float64)), -50, 50) - mu) / sd), [0, 0], [W, H])


@torch.no_grad()
def stage4_readout(records_dir="data/records_rand", n_eps=18, config="B"):
    """Feed #2: retrain the slot->position readout on PIXELS-ONLY pseudo-labels (the TransporterSeed
    positions) instead of true state. Score vs true (eval) and compare to the privileged readout."""
    dev = get_device()
    m, cfg = _load_frozen("jepa/entity_jepa_phaseB1_motion.pt", dev)
    ts = TransporterSeed(dev)
    Zb, pseudo, true = [], [], []
    for rec in load_records(records_dir, n_eps):
        f, s = _replay_single_frames(rec); acts = np.array(rec.actions)
        fr = f.astype(np.float32) / 255.0
        seed = _seed_for(ts, fr, acts, config)
        for t in range(STACK * STRIDE, len(s) - 1, STRIDE):
            if not s[t]["launched"] or t >= len(fr):
                continue
            idx = [max(0, t - (STACK - 1 - k) * STRIDE) for k in range(STACK)]
            obs = torch.from_numpy(fr[idx])[None].to(dev)
            z = m.bind_cond(obs, torch.from_numpy(seed[t])[None].to(dev))[0, BALL_SLOT].cpu().numpy()
            Zb.append(z)
            pseudo.append([(seed[t, 0, 0] + 1) / 2 * W, (seed[t, 0, 1] + 1) / 2 * H])   # pixels-only label
            true.append([s[t]["ball"]["x"], s[t]["ball"]["y"]])                          # eval label
    Zb = np.nan_to_num(np.clip(np.array(Zb), -50, 50)); pseudo = np.array(pseudo); true = np.array(true)
    n = len(Zb); tr, te = next(GroupShuffleSplit(1, test_size=0.3, random_state=0).split(Zb, groups=np.arange(n) % 6))
    def fit_score(Y):
        mu, sd = Zb[tr].mean(0), Zb[tr].std(0); sd[sd < 1e-4] = 1
        R = Ridge(1.0).fit((Zb[tr] - mu) / sd, Y[tr])
        return r2_score(true[te], R.predict((Zb[te] - mu) / sd))   # always scored vs TRUE
    r_pix = fit_score(pseudo); r_priv = fit_score(true)
    print("=" * 74)
    print(f"STAGE 4 (readout, feed #2) — slot->position readout, scored vs true ({n} frames)")
    print(f"   pixels-only pseudo-label R² {r_pix:.3f}  vs  privileged-label R² {r_priv:.3f}  "
          f"(Δ {r_priv-r_pix:+.3f})  -> {'PARITY' if r_priv-r_pix < 0.03 else 'GAP'}")
    print("=" * 74)
    return r_pix, r_priv


if __name__ == "__main__":
    import argparse
    a = argparse.ArgumentParser(); a.add_argument("--stage", default="3"); args = a.parse_args()
    if args.stage in ("3", "all"):
        stage3()
    if args.stage in ("4", "all"):
        stage4_budget(config="B")
    if args.stage in ("4r", "all"):
        stage4_readout(config="B")
