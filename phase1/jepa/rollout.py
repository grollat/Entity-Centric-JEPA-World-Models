"""
Bounce-rollout test (Phase 4/5) — does the relational predictor model the
dynamics, *independent of binding quality*?

The slots currently tile space rather than bind objects, but ball POSITION is
linearly readable from the slot set (~0.87). So we can test the DYNAMICS at the
state level regardless of tiling:

  1. fit a position readout R: slots -> ball (x, y) on REAL binder slots,
  2. find a trajectory window containing a true bounce event (from the sim),
  3. roll the predictor forward K steps from the pre-bounce slots,
  4. apply R to the PREDICTED slots -> predicted ball trajectory,
  5. compare to ground truth AND to a constant-velocity baseline.

The money test: a constant-velocity baseline MUST fail at a bounce (the ball
would pass through the wall). If the predictor's trajectory bends at the bounce
and beats constant-velocity, the relational dynamics learned reflection — even
with tiled slots. That de-risks the predictor and isolates binding as the
remaining problem.

  python -m jepa.rollout --ckpt jepa/entity_jepa_pred.pt \
      --records "data/records,data/records_rand" --out data/bounce_rollout.png
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jepa.models import EntityJEPA          # noqa: E402
from jepa.train import get_device           # noqa: E402
from jepa.data import SequenceDataset, load_records  # noqa: E402
from breakout_sim.core import BreakoutConfig  # noqa: E402
from breakout_sim.env import BreakoutEnv      # noqa: E402


@torch.no_grad()
def fit_readout(model, records, dev, stride, max_samples=8000):
    """Fit slots->ball(x,y) on REAL binder slots (Ridge + MLP)."""
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    from torch.utils.data import DataLoader
    ds = SequenceDataset(records, horizon=0, stride=stride)
    loader = DataLoader(ds, batch_size=256, shuffle=True)
    X, Y = [], []
    n = 0
    for obs_seq, acts, ball, paddle in loader:
        z = model.bind(obs_seq[:, 0].to(dev)).reshape(obs_seq.shape[0], -1).cpu().numpy()
        X.append(z); Y.append(ball[:, :2].numpy())
        n += z.shape[0]
        if n >= max_samples:
            break
    X = np.clip(np.nan_to_num(np.concatenate(X).astype(np.float64)), -50, 50)
    Y = np.concatenate(Y)
    mu, sd = X.mean(0), X.std(0); sd[sd < 1e-3] = 1.0
    Xs = (X - mu) / sd
    lin = Ridge(1.0).fit(Xs, Y)
    mlp = MLPRegressor((128, 128), max_iter=400, random_state=0).fit(Xs, Y)
    def readout(slots_flat, use_mlp=True):
        x = np.clip(np.nan_to_num(slots_flat.astype(np.float64)), -50, 50)
        x = (x - mu) / sd
        return (mlp if use_mlp else lin).predict(x)
    return readout


@torch.no_grad()
def latent_consistency(model, records, dev, stride, K, max_samples=6000):
    """Per-step relative MSE between PREDICTED slots and the binder's slots of the
    actual future frame. ~0 => latent rollout is valid (predicted slots stay on
    the encoder manifold). Large => the predictor's latent drifts off-manifold.
    Handles a >=2-timestep predictor window (slides the window, feeds predictions
    back)."""
    from torch.utils.data import DataLoader
    win = getattr(model, "pred_window", 1)
    ds = SequenceDataset(records, horizon=K + win - 1, stride=stride)
    loader = DataLoader(ds, batch_size=128, shuffle=True)
    num = np.zeros(K); den = np.zeros(K)
    n = 0
    for obs_seq, acts, ball, paddle in loader:
        obs_seq = obs_seq.to(dev); acts = acts.to(dev)
        if win == 1:
            z = model.bind(obs_seq[:, 0])
            for i in range(K):
                z = model.predictor(z, acts[:, i])
                zb = model.bind(obs_seq[:, i + 1])
                num[i] += ((z - zb) ** 2).sum().item(); den[i] += (zb ** 2).sum().item()
        else:  # 2-step window: seed bind(0),bind(1); predict 2..K+1
            residual = getattr(model, "pred_residual", False)
            wlist = [model.bind(obs_seq[:, j]) for j in range(win)]
            for i in range(K):
                out = model.predictor(torch.stack(wlist, 1), acts[:, win - 1 + i])
                zhat = wlist[-1] + out if residual else out
                zb = model.bind(obs_seq[:, win + i])
                num[i] += ((zhat - zb) ** 2).sum().item(); den[i] += (zb ** 2).sum().item()
                wlist = wlist[1:] + [zhat]
        n += obs_seq.shape[0]
        if n >= max_samples:
            break
    return num / np.maximum(den, 1e-9)


def _strided_stack(frames, end, stack, stride):
    idx = [max(0, end - (stack - 1 - k) * stride) for k in range(stack)]
    return frames[idx].astype(np.float32) / 255.0


def find_bounce_window(rec, stride, K, stack=4, kind=("wall_bounce", "paddle_bounce", "brick_hit")):
    """Replay a record; return (frames, states, t0) where a bounce occurs ~2
    strided steps into a K-step window."""
    env = BreakoutEnv(BreakoutConfig.from_dict(rec.config), obs_size=84,
                      frame_stack=1, grayscale=True, scale_obs=False)
    obs, info = env.reset(seed=rec.seed)
    frames = [obs[0]]; states = [info]
    for a in rec.actions:
        obs, r, term, trunc, info = env.step(int(a))
        frames.append(obs[0]); states.append(info)
        if term or trunc:
            break
    frames = np.stack(frames)
    T = len(frames) - 1
    lead = 2 * stride
    for tb in range(lead + stack * stride, T - K * stride):
        if any(any(e.startswith(k) for k in kind) for e in states[tb]["events"]):
            return frames, states, tb - lead   # start the window `lead` ticks before the bounce
    return None


@torch.no_grad()
def rollout(model, frames, states, t0, actions_full, dev, stride, K, stack=4):
    """Roll the predictor K strided steps from t0; return predicted/bind ball slots.
    Handles a >=2-timestep predictor window (seed from real binds, feed back)."""
    win = getattr(model, "pred_window", 1)
    bind_at = lambda t: model.bind(torch.from_numpy(_strided_stack(frames, t, stack, stride))[None].to(dev))
    act_at = lambda t: torch.tensor([int(actions_full[min(t, len(actions_full) - 1)])], device=dev)
    if win == 1:
        z = bind_at(t0)
        pred_slots = [z]
        for i in range(K):
            z = model.predictor(z, act_at(t0 + i * stride))
            pred_slots.append(z)
    else:  # seed the window with the first `win` real binds, then roll
        residual = getattr(model, "pred_residual", False)
        wlist = [bind_at(t0 + j * stride) for j in range(win)]
        pred_slots = list(wlist)                       # first `win` are real (anchor)
        for i in range(K - win + 1):
            out = model.predictor(torch.stack(wlist, 1), act_at(t0 + (win - 1 + i) * stride))
            zhat = wlist[-1] + out if residual else out
            pred_slots.append(zhat)
            wlist = wlist[1:] + [zhat]
    bind_slots = [bind_at(t0 + i * stride) for i in range(K + 1)]
    flat = lambda zz: zz.reshape(1, -1).cpu().numpy()
    return ([flat(z) for z in pred_slots], [flat(z) for z in bind_slots])


def main(ckpt, records_dir, out, K=5, episode_pick=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dev = get_device()
    sd = torch.load(ckpt, map_location=dev)
    cfg = sd["config"]; stride = cfg.get("stride", 2)
    model = EntityJEPA(num_slots=cfg["num_slots"], d_slot=cfg["d_slot"],
                       use_decoder=cfg.get("use_decoder", False),
                       pred_window=cfg.get("pred_window", 1)).to(dev)
    missing, unexpected = model.load_state_dict(sd["model"], strict=False)
    assert not any("predictor" in k for k in missing), f"predictor not loaded: {missing}"
    model.pred_residual = cfg.get("residual", False)
    model.eval()

    records = load_records(records_dir, limit=20)
    print(f"fitting position readout (stride={stride}) ...")
    R = fit_readout(model, records, dev, stride)

    cons = latent_consistency(model, records, dev, stride, K)
    print(f"\nLATENT CONSISTENCY (predicted vs binder-future, rel MSE per step):")
    print("   " + "  ".join(f"k{i+1}:{c:.2f}" for i, c in enumerate(cons)))
    if cons[-1] > 0.5 or cons[0] > 0.3:
        print("   -> predicted slots drift OFF the binder manifold and COMPOUND (lam_inv=0).")
        print("      A binder-fit readout is INVALID on predicted slots; the rollout-error")
        print("      numbers below reflect that drift, not (only) dynamics. This model can't")
        print("      be rolled/planned in latent space. Fix: re-add a latent target")
        print("      (EMA/stop-grad) so prediction stays on-manifold without the laziness.")
    else:
        print("   -> predicted slots stay on-manifold; latent rollout / readout is valid.")

    # find an episode with a usable bounce window
    win = None
    for rec in records:
        win = find_bounce_window(rec, stride, K)
        if win is not None:
            chosen = rec
            break
    if win is None:
        raise SystemExit("no bounce window found")
    frames, states, t0 = win
    print(f"bounce window in {chosen.game_id} at t0={t0} (stride={stride}, K={K})")

    pred_slots, bind_slots = rollout(model, frames, states, t0, chosen.actions, dev, stride, K)
    ticks = [t0 + i * stride for i in range(K + 1)]
    true_xy = np.array([[states[t]["ball"]["x"], states[t]["ball"]["y"]] for t in ticks])
    # LINEAR readout + clip to the field: the MLP readout extrapolates wildly on
    # single off-distribution slots, manufacturing absurd errors; a linear map is
    # the honest, bounded read of an on-manifold rollout.
    W, H = 200.0, 240.0
    rd = lambda s: np.clip(R(s, use_mlp=False)[0], [0, 0], [W, H])
    pred_xy = np.array([rd(s) for s in pred_slots])
    bind_xy = np.array([rd(s) for s in bind_slots])
    # constant-velocity baseline from the true velocity at t0
    v0 = np.array([states[t0]["ball"]["vx"], states[t0]["ball"]["vy"]])
    cv_xy = np.array([true_xy[0] + v0 * (i * stride) for i in range(K + 1)])
    # which step is the bounce
    bounce_steps = [i for i, t in enumerate(ticks)
                    if any(e.endswith("bounce") or e.startswith("brick_hit")
                           for e in states[t]["events"])]

    # errors (vs true)
    def err(a):
        return np.linalg.norm(a - true_xy, axis=1)
    e_pred, e_cv, e_bind = err(pred_xy), err(cv_xy), err(bind_xy)
    print(f"\n{'step':>4} {'tick':>5} {'true(x,y)':>14} {'pred err':>9} {'const-vel err':>13} {'bind-ceil err':>13}")
    for i in range(K + 1):
        mark = " <-BOUNCE" if i in bounce_steps else ""
        print(f"{i:>4} {ticks[i]:>5} ({true_xy[i,0]:6.1f},{true_xy[i,1]:6.1f}) "
              f"{e_pred[i]:9.2f} {e_cv[i]:13.2f} {e_bind[i]:13.2f}{mark}")
    print(f"\nmean pred err {e_pred[1:].mean():.2f} vs const-vel {e_cv[1:].mean():.2f} "
          f"(readout ceiling {e_bind[1:].mean():.2f}) [sim units, field {cfg.get('stride') and ''}200x240]")
    verdict = "PREDICTOR BEATS const-velocity -> learned dynamics/reflection" if \
        e_pred[1:].mean() < e_cv[1:].mean() else "predictor NOT beating const-velocity"
    print("VERDICT:", verdict)

    # plot trajectories
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    for a in (true_xy, pred_xy, cv_xy, bind_xy):
        pass
    ax[0].plot(true_xy[:, 0], true_xy[:, 1], "o-", label="true", color="k")
    ax[0].plot(pred_xy[:, 0], pred_xy[:, 1], "s--", label="predicted (rollout)", color="tab:red")
    ax[0].plot(cv_xy[:, 0], cv_xy[:, 1], "^:", label="const-velocity", color="tab:gray")
    ax[0].plot(bind_xy[:, 0], bind_xy[:, 1], "x-", label="readout ceiling", color="tab:green", alpha=0.6)
    for i in bounce_steps:
        ax[0].scatter([true_xy[i, 0]], [true_xy[i, 1]], s=160, facecolors="none",
                      edgecolors="blue", linewidths=2, label="bounce" if i == bounce_steps[0] else None)
    ax[0].set_title("ball trajectory through a bounce"); ax[0].invert_yaxis()
    ax[0].set_xlabel("x"); ax[0].set_ylabel("y"); ax[0].legend(fontsize=8)
    ax[1].plot(range(K + 1), e_pred, "s--", label="predicted", color="tab:red")
    ax[1].plot(range(K + 1), e_cv, "^:", label="const-velocity", color="tab:gray")
    ax[1].plot(range(K + 1), e_bind, "x-", label="readout ceiling", color="tab:green", alpha=0.6)
    for i in bounce_steps:
        ax[1].axvline(i, color="blue", ls=":", alpha=0.5)
    ax[1].set_title("position error vs rollout step"); ax[1].set_xlabel("step"); ax[1].set_ylabel("err (sim units)")
    ax[1].legend(fontsize=8)
    fig.suptitle(f"Bounce rollout — {chosen.game_id}  (predictor de-risk, tiled slots)")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="jepa/entity_jepa_pred.pt")
    p.add_argument("--records", default="data/records,data/records_rand")
    p.add_argument("--out", default="data/bounce_rollout.png")
    p.add_argument("--K", type=int, default=5)
    args = p.parse_args()
    main(args.ckpt, args.records, args.out, K=args.K)
