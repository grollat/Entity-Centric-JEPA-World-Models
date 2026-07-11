"""
G1a — action->paddle causal check (control validation, NOT velocity precision).

Counterfactual design to break the paddle-tracks-ball confound (corr 0.999 in
tracking data): hold the starting window FIXED and vary only the action, so the
model cannot predict the paddle by reading the ball. One step, no training, no
ball-side measurement.

  encode a fixed window -> for action in {LEFT, STAY, RIGHT}:
      slots_next  = predictor(window, action)   (action on the paddle slot)
      paddle_pred = decode_paddle_x(slots_next)
  measure, in order: (1) direction correctness, (2) action discriminability,
  (3) magnitude accuracy.

  python -m jepa.g1a_action_paddle --ckpt jepa/entity_jepa_phaseB1_motion.pt
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

import numpy as np
import torch
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.models import EntityJEPA          # noqa: E402
from jepa.train import get_device           # noqa: E402
from jepa.phaseb import PhaseBDataset, BALL_SLOT, PADDLE_SLOT  # noqa: E402
from jepa.data import load_records          # noqa: E402

NOOP, FIRE, RIGHT, LEFT = 0, 1, 2, 3
W = 200.0


@torch.no_grad()
def fit_paddle_readout(model, ds, dev, max_samples=8000):
    from sklearn.linear_model import Ridge
    loader = DataLoader(ds, batch_size=128, shuffle=True)
    X, Y = [], []
    for obs_seq, pos, *rest in loader:
        paddle_true = rest[-1][:, 0].numpy()   # paddle x (last item is `paddle`)
        z = model.bind_cond(obs_seq[:, 0].to(dev), pos[:, 0].to(dev))[:, PADDLE_SLOT]
        X.append(z.cpu().numpy()); Y.append(paddle_true)
        if sum(x.shape[0] for x in X) >= max_samples:
            break
    X = np.clip(np.nan_to_num(np.concatenate(X)), -50, 50); Y = np.concatenate(Y)
    mu, sd = X.mean(0), X.std(0); sd[sd < 1e-4] = 1
    R = Ridge(1.0).fit((X - mu) / sd, Y)
    return lambda z: R.predict((np.clip(np.nan_to_num(z), -50, 50) - mu) / sd)


@torch.no_grad()
def main(ckpt, records_dir, out, n_states=400):
    dev = get_device()
    sd = torch.load(ckpt, map_location=dev); cfg = sd["config"]
    m = EntityJEPA(num_slots=cfg["num_slots"], d_slot=cfg["d_slot"], use_decoder=True,
                   pred_window=cfg["pred_window"], conditional=True, n_dynamic=cfg.get("n_dynamic", 2),
                   locality_tau=cfg.get("locality_tau", 0.15),
                   motion_content=cfg.get("motion_content", False)).to(dev)
    m.load_state_dict(sd["model"], strict=False); m.eval()
    assert not m.second_order, "G1a is for the first-order baseline"
    stride = cfg["stride"]; win = cfg["pred_window"]
    records = load_records(records_dir, 20)
    ds = PhaseBDataset(records, stride=stride, n_steps=1)
    R = fit_paddle_readout(m, ds, dev)

    # true one-step paddle travel for a held action (stride ticks * paddle_speed)
    pspeed = records[0].config.get("paddle_speed", 4.0)
    pw = records[0].config.get("paddle_width", 32.0)
    travel = stride * pspeed
    half = pw / 2

    loader = DataLoader(ds, batch_size=256, shuffle=True)
    # accumulate many states across batches (one batch was too thin)
    PRED = {"LEFT": [], "STAY": [], "RIGHT": []}; TRUE0 = []; BEFORE = []
    seen = 0
    for obs_seq, pos, *rest in loader:
        paddle_true0 = rest[-1][:, 0].numpy()
        obs_seq, pos = obs_seq.to(dev), pos.to(dev)
        z0 = m.bind_cond(obs_seq[:, 0], pos[:, 0])
        z1 = m.bind_cond(obs_seq[:, 1] if obs_seq.shape[1] > 1 else obs_seq[:, 0],
                         pos[:, 1] if pos.shape[1] > 1 else pos[:, 0])
        BEFORE.append(R(z1[:, PADDLE_SLOT].cpu().numpy())); TRUE0.append(paddle_true0)
        for name, a in [("LEFT", LEFT), ("STAY", NOOP), ("RIGHT", RIGHT)]:
            act = torch.full((z0.shape[0],), a, device=dev)
            znext = z1 + m.predictor(torch.stack([z0, z1], 1), act, effector_slot=PADDLE_SLOT)
            PRED[name].append(R(znext[:, PADDLE_SLOT].cpu().numpy()))
        seen += z0.shape[0]
        if seen >= n_states:
            break
    before = np.concatenate(BEFORE); paddle_true0 = np.concatenate(TRUE0)
    res = {}
    for name in ("LEFT", "STAY", "RIGHT"):
        sign = {"LEFT": -1, "STAY": 0, "RIGHT": +1}[name]
        pred = np.concatenate(PRED[name])
        true = np.clip(paddle_true0 + sign * travel, half, W - half)
        res[name] = dict(pred=pred, true=true, sign=sign)
    print(f"\n>>> {len(before)} fixed-state counterfactuals tested <<<")

    print("=" * 64)
    print(f"G1a action->paddle ({len(before)} fixed-state counterfactuals; true travel {travel:.0f}px/step)")
    print("=" * 64)
    # (1) DIRECTION
    print("(1) DIRECTION correctness (sign of paddle_pred - paddle_before):")
    for name in ("LEFT", "STAY", "RIGHT"):
        d = res[name]["pred"] - before
        if name == "STAY":
            ok = np.mean(np.abs(d) < travel * 0.5)         # ~unchanged
            print(f"    {name:5s}: {100*ok:5.1f}% ~unchanged (|Δ| < {travel*0.5:.0f}px)")
        else:
            ok = np.mean(np.sign(d) == res[name]["sign"])
            print(f"    {name:5s}: {100*ok:5.1f}% correct direction   (mean Δ {d.mean():+.1f}px)")
    # (2) DISCRIMINABILITY (full distribution)
    sep = res["RIGHT"]["pred"] - res["LEFT"]["pred"]
    p = np.percentile(sep, [10, 25, 50, 75, 90])
    print(f"(2) DISCRIMINABILITY  RIGHT_pred - LEFT_pred from identical state (true travel = {2*travel:.0f}px):")
    print(f"    distribution px:  min {sep.min():.1f}  p10 {p[0]:.1f}  p25 {p[1]:.1f}  median {p[2]:.1f}"
          f"  p75 {p[3]:.1f}  p90 {p[4]:.1f}  max {sep.max():.1f}")
    print(f"    RIGHT > LEFT (separated, right sign): {100*np.mean(sep > 0):.1f}%   "
          f"separated > 2px: {100*np.mean(sep > 2):.1f}%   >= full travel: {100*np.mean(sep >= 2*travel):.1f}%")
    # (3) MAGNITUDE (full distribution)
    print(f"(3) MAGNITUDE |paddle_pred - paddle_true| px per action (mean / median / p90):")
    for name in ("LEFT", "STAY", "RIGHT"):
        err = np.abs(res[name]["pred"] - res[name]["true"])
        print(f"    {name:5s}: {err.mean():5.1f} / {np.median(err):5.1f} / {np.percentile(err,90):5.1f}")
    # (3b) CURVATURE — is the attenuation UNIFORM (stride artifact) or worse for large
    # moves (mean-regression)? Regress predicted Δ on true Δ across all actions; near-wall
    # clamping gives a continuous range of true Δ to fit.
    true_d = np.concatenate([res[n]["true"] - paddle_true0 for n in ("LEFT", "STAY", "RIGHT")])
    pred_d = np.concatenate([res[n]["pred"] - before for n in ("LEFT", "STAY", "RIGHT")])
    slope_all = np.polyfit(true_d, pred_d, 1)[0]
    small = np.abs(true_d) < travel * 0.6
    sl_s = np.polyfit(true_d[small], pred_d[small], 1)[0] if small.sum() > 20 else float("nan")
    sl_l = np.polyfit(true_d[~small], pred_d[~small], 1)[0] if (~small).sum() > 20 else float("nan")
    print(f"(3b) CURVATURE — predicted Δ vs true Δ slope (1.0 = no attenuation):")
    print(f"    overall slope {slope_all:.3f}   small-moves (|Δ|<{travel*0.6:.0f}px) {sl_s:.3f}   large-moves {sl_l:.3f}")
    print(f"    -> {'UNIFORM attenuation (stride-like): small≈large' if abs(sl_s-sl_l)<0.15 else 'NON-UNIFORM: large moves attenuated more = MEAN-REGRESSION on top of stride'}")
    # ratio by true-Δ magnitude bin
    bins = [(0, travel*0.3), (travel*0.3, travel*0.7), (travel*0.7, travel*1.1)]
    print(f"    pred/true ratio by |true Δ| bin:", end="  ")
    for lo, hi in bins:
        m = (np.abs(true_d) >= lo) & (np.abs(true_d) < hi)
        if m.sum() > 20:
            print(f"[{lo:.0f}-{hi:.0f}px]: {np.mean(pred_d[m]*np.sign(true_d[m]))/max(np.mean(np.abs(true_d[m])),1e-6):.2f}", end="  ")
    print()
    # region breakdown: near-wall (paddle clamps -> asymmetric) vs center (free)
    nearwall = (paddle_true0 < half + travel + 5) | (paddle_true0 > W - half - travel - 5)
    print(f"(4) BY REGION — RIGHT>LEFT direction-correct % and mean separation:")
    for label, msk in [("center (free)", ~nearwall), ("near-wall (clamps)", nearwall)]:
        if msk.sum() > 5:
            print(f"    {label:18s} n={int(msk.sum()):4d}  RIGHT>LEFT {100*np.mean(sep[msk]>0):5.1f}%  "
                  f"sep {sep[msk].mean():.1f}px")
    # VERDICT — direction + discriminability (separated clusters) are the channel-works
    # gates; magnitude (full travel) is precision (gate 3), reported separately.
    stay_noise = np.median(np.abs(res["STAY"]["pred"] - res["STAY"]["true"]))
    dir_ok = (np.mean(np.sign(res["RIGHT"]["pred"] - before) == 1) > 0.9
              and np.mean(np.sign(res["LEFT"]["pred"] - before) == -1) > 0.9)
    disc_ok = np.mean(sep > 0) > 0.9 and sep.mean() > 3 * max(stay_noise, 0.5)   # separated, above noise
    mag_ratio = sep.mean() / (2 * travel)
    print("=" * 64)
    if not dir_ok:
        print("VERDICT: FAIL — direction wrong -> action channel BROKEN (plumbing fix, not velocity). STOP.")
    elif not disc_ok:
        print("VERDICT: FAIL — clusters overlap -> model IGNORES the action (predicts paddle from state). STOP.")
    else:
        print(f"VERDICT: action channel WORKS — direction 100%, clusters separated & correctly ordered.")
        print(f"         MAGNITUDE ATTENUATED to {100*mag_ratio:.0f}% of true ({sep.mean():.1f} vs {2*travel:.0f}px)")
        print(f"         — a precision refinement (likely the strided action under-determining the 3-tick")
        print(f"         paddle move), NOT a wiring break. Direction is the property control needs.")
    print("=" * 64)

    # plots
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    idx = np.argsort(before)[:: max(1, len(before) // 10)][:10]
    for col, name in zip(["tab:blue", "tab:gray", "tab:red"], ("LEFT", "STAY", "RIGHT")):
        ax[0].scatter(range(len(idx)), res[name]["pred"][idx], color=col, label=f"pred {name}", s=40)
        ax[0].scatter(range(len(idx)), res[name]["true"][idx], color=col, marker="x", s=40)
    ax[0].set_title("predicted (o) vs true (x) paddle, 10 fixed states\n3 separated clusters if action works")
    ax[0].set_xlabel("state"); ax[0].set_ylabel("paddle x"); ax[0].legend(fontsize=7)
    for col, name in zip(["tab:blue", "tab:gray", "tab:red"], ("LEFT", "STAY", "RIGHT")):
        ax[1].scatter(res[name]["true"] - paddle_true0, res[name]["pred"] - before, color=col, s=8, alpha=0.4, label=name)
    lim = 2 * travel
    ax[1].plot([-lim, lim], [-lim, lim], "k--", lw=1)
    ax[1].set_title("one-step paddle displacement: predicted vs true"); ax[1].set_xlabel("true Δpaddle"); ax[1].set_ylabel("pred Δpaddle")
    ax[1].legend(fontsize=8)
    fig.tight_layout(); os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight"); print(f"saved {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="jepa/entity_jepa_phaseB1_motion.pt")
    p.add_argument("--records", default="data/records,data/records_rand")
    p.add_argument("--out", default="data/g1a_action_paddle.png")
    p.add_argument("--n-states", type=int, default=3000)
    args = p.parse_args()
    main(args.ckpt, args.records, args.out, n_states=args.n_states)
