"""
Phase-B bounce rollout (crutch-honest) + the bounce-step analysis.

Seed the predictor window from the first two frames' TRUE positions, then roll
forward K steps WITH NO FUTURE FRAMES — the predictor must propagate the ball
slot itself (no fed delta to lean on). Read the ball position from the PREDICTED
ball-slot via a readout fit on real ball-slots.

The answer to "did it learn the interaction" lives at the BOUNCE STEP, not the
straight segments: on the straights, predicted ≈ ground-truth ≈ constant-velocity
(all agree). At the bounce, constant-velocity goes straight through the wall;
ground-truth reverses; predicted bends iff it learned the collision. So we report
the three-curve overlay, rel-error vs k, AND the bounce-step error separated from
the straight-segment error.

  python -m jepa.phaseb_rollout --ckpt jepa/entity_jepa_phaseB1_posbind.pt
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
from jepa.phaseb import PhaseBDataset, BALL_SLOT, PADDLE_SLOT   # noqa: E402
from jepa.data import _replay_single_frames, load_records       # noqa: E402

W, H = 200.0, 240.0
STACK = 4


def _norm(x, y):
    return np.array([x / W * 2 - 1, y / H * 2 - 1], np.float32)


@torch.no_grad()
def fit_ball_readout(model, records, dev, stride, max_samples=8000):
    from sklearn.linear_model import Ridge
    from torch.utils.data import DataLoader
    ds = PhaseBDataset(records, stride=stride, n_steps=1)
    loader = DataLoader(ds, batch_size=128, shuffle=True)
    X, Y = [], []
    for obs_seq, pos, actions, pb, pp, _bv, _bm, ball, paddle in loader:
        z = model.bind_cond(obs_seq[:, 0].to(dev), pos[:, 0].to(dev))
        X.append(z[:, BALL_SLOT].cpu().numpy()); Y.append(ball[:, :2].numpy())
        if sum(x.shape[0] for x in X) >= max_samples:
            break
    X = np.clip(np.nan_to_num(np.concatenate(X).astype(np.float64)), -50, 50)
    Y = np.concatenate(Y)
    mu, sd = X.mean(0), X.std(0); sd[sd < 1e-4] = 1
    lin = Ridge(1.0).fit((X - mu) / sd, Y)
    return lambda z: np.clip(lin.predict((np.clip(np.nan_to_num(z.astype(np.float64)), -50, 50) - mu) / sd), [0, 0], [W, H])


def replay_with_positions(rec, stride, K):
    env_frames, states = _replay_single_frames(rec)
    py = rec.config.get("paddle_y", 220.0)
    pos = np.stack([np.stack([_norm(st["ball"]["x"], st["ball"]["y"]),
                              _norm(st["paddle"]["x"], py)]) for st in states])  # (T+1,2,2)
    T = env_frames.shape[0] - 1
    lead = 2 * stride
    for tb in range(lead + STACK * stride, T - K * stride):
        if any(e.endswith("bounce") or e.startswith("brick_hit") for e in states[tb]["events"]):
            return env_frames, pos, states, tb - lead, tb
    return None


def _stack_at(frames, end, stride):
    idx = [max(0, end - (STACK - 1 - k) * stride) for k in range(STACK)]
    return frames[idx].astype(np.float32) / 255.0


@torch.no_grad()
def crutch_rollout(model, frames, pos, t0, actions_full, dev, stride, K, win=2):
    """Seed from true positions, then roll WITHOUT future frames (model.roll handles
    first-order windowed and second-order explicit-velocity uniformly)."""
    nseed = 1 if model.second_order else win
    seed = [model.bind_cond(torch.from_numpy(_stack_at(frames, t0 + j * stride, stride))[None].to(dev),
                            torch.from_numpy(pos[t0 + j * stride])[None].to(dev)) for j in range(nseed)]
    actions = [torch.tensor([int(actions_full[min(t0 + j * stride, len(actions_full) - 1)])], device=dev)
               for j in range(K + 1)]
    vseed = None
    if model.second_order:
        vseed = torch.from_numpy(pos[t0 + stride] - pos[t0])[None].to(dev)   # true vel at seed
    xs = model.roll(seed, actions, K, vseed=vseed, effector_slot=PADDLE_SLOT)
    return [x[:, BALL_SLOT].cpu().numpy() for x in xs]


def find_all_bounces(rec, stride, K):
    """All usable bounce windows in an episode, with type + which axis reversed."""
    frames, states = _replay_single_frames(rec)
    py = rec.config.get("paddle_y", 220.0)
    pos = np.stack([np.stack([_norm(st["ball"]["x"], st["ball"]["y"]),
                              _norm(st["paddle"]["x"], py)]) for st in states])
    T = frames.shape[0] - 1
    lead = 2 * stride
    out = []
    for tb in range(lead + STACK * stride, T - K * stride):
        evs = states[tb]["events"]
        kind = ("paddle" if any(e == "paddle_bounce" for e in evs)
                else "brick" if any(e.startswith("brick_hit") for e in evs)
                else "wall" if any(e == "wall_bounce" for e in evs) else None)
        if kind is None:
            continue
        # which velocity component reversed (compare a tick before/after)
        vb = states[max(0, tb - stride)]["ball"]; va = states[min(T, tb + stride)]["ball"]
        rev_x = np.sign(vb["vx"]) != np.sign(va["vx"]) and abs(vb["vx"]) > 0.1
        rev_y = np.sign(vb["vy"]) != np.sign(va["vy"]) and abs(vb["vy"]) > 0.1
        axis = "x" if rev_x and not rev_y else "y" if rev_y and not rev_x else "xy"
        out.append((frames, pos, states, tb - lead, tb, kind, axis))
    return out


@torch.no_grad()
def multi_window(ckpt, records_dir, K=6, per_type=10):
    dev = get_device()
    sd = torch.load(ckpt, map_location=dev); cfg = sd["config"]
    m = EntityJEPA(num_slots=cfg["num_slots"], d_slot=cfg["d_slot"], use_decoder=True,
                   pred_window=cfg["pred_window"], conditional=True,
                   n_dynamic=cfg.get("n_dynamic", 2),
                   locality_tau=cfg.get("locality_tau", 0.15),
                   motion_content=cfg.get("motion_content", False)).to(dev)
    m.load_state_dict(sd["model"], strict=False); m.eval()
    stride = cfg["stride"]
    records = load_records(records_dir, 20)
    R = fit_ball_readout(m, records, dev, stride)

    rows = []   # per window: (kind, axis, straight_err, post_x, post_y, post_tot, cv_post)
    examples = {}   # one trajectory per type for the overlay plot
    counts = {}
    for rec in records:
        for win in find_all_bounces(rec, stride, K):
            frames, pos, states, t0, tb, kind, axis = win
            key = (kind, axis)
            counts[key] = counts.get(key, 0) + 1
            if counts[key] > per_type:
                continue
            ball_slots = crutch_rollout(m, frames, pos, t0, rec.actions, dev, stride, K)
            ticks = [t0 + i * stride for i in range(K + 1)]
            true_xy = np.array([[states[t]["ball"]["x"], states[t]["ball"]["y"]] for t in ticks])
            pred_xy = np.array([R(b)[0] for b in ball_slots])
            v0 = np.array([states[t0]["ball"]["vx"], states[t0]["ball"]["vy"]])
            cv_xy = np.array([true_xy[0] + v0 * (i * stride) for i in range(K + 1)])
            bs = (tb - t0) // stride
            if kind not in examples:     # keep a clear example per bounce type
                examples[kind] = (true_xy, pred_xy, cv_xy, bs)
            straight = [i for i in range(1, K + 1) if i < bs]
            post = [i for i in range(1, K + 1) if i >= bs]
            if not post:
                continue
            d = pred_xy - true_xy
            rows.append((kind, axis,
                         float(np.mean(np.abs(d[straight]).sum(1))) if straight else 0.0,
                         float(np.mean(np.abs(d[post, 0]))), float(np.mean(np.abs(d[post, 1]))),
                         float(np.mean(np.linalg.norm(d[post], axis=1))),
                         float(np.mean(np.linalg.norm((cv_xy - true_xy)[post], axis=1)))))

    print(f"\n{len(rows)} bounce windows.  Per (type, reversed-axis):")
    print(f"  {'type':>7} {'axis':>4} {'n':>3} {'straight':>9} {'post_x':>7} {'post_y':>7} "
          f"{'post_tot':>9} {'cv_post':>8} {'beats_cv':>8}")
    import collections
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r[0], r[1])].append(r)
    allx, ally = [], []
    for (kind, axis), g in sorted(groups.items()):
        n = len(g)
        st = np.mean([r[2] for r in g]); px = np.mean([r[3] for r in g])
        pyv = np.mean([r[4] for r in g]); pt = np.mean([r[5] for r in g]); cv = np.mean([r[6] for r in g])
        allx += [r[3] for r in g]; ally += [r[4] for r in g]
        print(f"  {kind:>7} {axis:>4} {n:>3} {st:9.2f} {px:7.2f} {pyv:7.2f} {pt:9.2f} {cv:8.2f} "
              f"{'YES' if pt < 0.6*cv else 'no':>8}")
    print(f"\n--- x-drift systematicity (is post-bounce x-error >> y-error across windows?) ---")
    print(f"  mean post-bounce |x-err| = {np.mean(allx):.2f}   |y-err| = {np.mean(ally):.2f}   "
          f"ratio x/y = {np.mean(allx)/max(np.mean(ally),1e-6):.2f}")
    print(f"  -> {'SYSTEMATIC x-drift (reflection-geometry, relational fix)' if np.mean(allx) > 1.6*np.mean(ally) else 'x and y comparable (no systematic axis error)'}")

    # ---- summary plot ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = sorted(groups.keys())
    labels = [f"{k}\n{a}" for k, a in keys]
    pred_b = [np.mean([r[5] for r in groups[k]]) for k in keys]
    cv_b = [np.mean([r[6] for r in groups[k]]) for k in keys]
    ex_types = [t for t in ("brick", "paddle", "wall") if t in examples]
    fig, ax = plt.subplots(1, 1 + len(ex_types), figsize=(4 + 3 * len(ex_types), 4.2))
    x = np.arange(len(keys))
    ax[0].bar(x - 0.2, pred_b, 0.4, label="predicted", color="tab:red")
    ax[0].bar(x + 0.2, cv_b, 0.4, label="constant-velocity", color="tab:gray")
    ax[0].set_xticks(x); ax[0].set_xticklabels(labels, fontsize=7)
    ax[0].set_ylabel("post-bounce error (sim units)")
    ax[0].set_title(f"{len(rows)} bounce windows: predicted vs const-velocity")
    ax[0].legend(fontsize=8)
    for j, t in enumerate(ex_types):
        true_xy, pred_xy, cv_xy, bs = examples[t]
        a = ax[1 + j]
        a.plot(true_xy[:, 0], true_xy[:, 1], "o-", color="k", label="truth")
        a.plot(pred_xy[:, 0], pred_xy[:, 1], "s--", color="tab:red", label="pred")
        a.plot(cv_xy[:, 0], cv_xy[:, 1], "^:", color="tab:gray", label="const-vel")
        a.scatter([true_xy[bs, 0]], [true_xy[bs, 1]], s=140, facecolors="none",
                  edgecolors="blue", linewidths=2)
        a.invert_yaxis(); a.set_title(f"{t} bounce"); a.legend(fontsize=7)
    fig.suptitle("Phase-B bounce dynamics (crutch rollout, no fed frames)")
    fig.tight_layout(); fig.savefig("data/bounce_phaseB_multi.png", dpi=110, bbox_inches="tight")
    print("saved data/bounce_phaseB_multi.png")


@torch.no_grad()
def chain_rollout(ckpt, records_dir, K=12, per_window_cap=60):
    """Compounding test: roll K steps (no fed frames) through windows containing
    >=2 bounces; bin error by how many bounces have been TRAVERSED so far. If the
    per-window win holds under chaining, error grows gently with bounce-count
    instead of exploding after the 2nd."""
    import collections
    dev = get_device()
    sd = torch.load(ckpt, map_location=dev); cfg = sd["config"]
    m = EntityJEPA(num_slots=cfg["num_slots"], d_slot=cfg["d_slot"], use_decoder=True,
                   pred_window=cfg["pred_window"], conditional=True,
                   n_dynamic=cfg.get("n_dynamic", 2),
                   locality_tau=cfg.get("locality_tau", 0.15),
                   motion_content=cfg.get("motion_content", False)).to(dev)
    m.load_state_dict(sd["model"], strict=False); m.eval()
    stride = cfg["stride"]; win = cfg["pred_window"]
    records = load_records(records_dir, 20)
    R = fit_ball_readout(m, records, dev, stride)

    by_count = collections.defaultdict(lambda: [[], []])   # cum_bounces -> [pred_errs, cv_errs]
    examples = []; n_win = 0
    is_bounce = lambda evs: any(e.endswith("bounce") or e.startswith("brick_hit") for e in evs)
    for rec in records:
        frames, states = _replay_single_frames(rec)
        py = rec.config.get("paddle_y", 220.0)
        pos = np.stack([np.stack([_norm(st["ball"]["x"], st["ball"]["y"]),
                                  _norm(st["paddle"]["x"], py)]) for st in states])
        T = frames.shape[0] - 1
        for t0 in range(STACK * stride, T - K * stride, stride):
            ticks = [t0 + i * stride for i in range(K + 1)]
            nb = sum(is_bounce(states[t]["events"]) for t in ticks[win:])
            if nb < 2:
                continue
            n_win += 1
            if n_win > per_window_cap:
                break
            ball_slots = crutch_rollout(m, frames, pos, t0, rec.actions, dev, stride, K, win)
            true_xy = np.array([[states[t]["ball"]["x"], states[t]["ball"]["y"]] for t in ticks])
            pred_xy = np.array([R(b)[0] for b in ball_slots])
            v0 = np.array([states[t0]["ball"]["vx"], states[t0]["ball"]["vy"]])
            cv_xy = np.array([true_xy[0] + v0 * (i * stride) for i in range(K + 1)])
            e_pred = np.linalg.norm(pred_xy - true_xy, axis=1)
            e_cv = np.linalg.norm(cv_xy - true_xy, axis=1)
            cum = 0
            for i in range(win, K + 1):
                cum += is_bounce(states[ticks[i]]["events"])
                by_count[cum][0].append(e_pred[i]); by_count[cum][1].append(e_cv[i])
            if len(examples) < 3:
                examples.append((true_xy, pred_xy, cv_xy,
                                 [i for i in range(K + 1) if is_bounce(states[ticks[i]]["events"])]))
        if n_win > per_window_cap:
            break

    print(f"\n{n_win} multi-bounce windows (>=2 bounces in {K} steps). Error binned by bounces traversed:")
    print(f"  {'bounces':>8} {'n':>5} {'pred_err':>9} {'cv_err':>8} {'pred/cv':>8}")
    for c in sorted(by_count):
        p, cv = by_count[c]
        if len(p) < 3:
            continue
        print(f"  {c:>8} {len(p):>5} {np.mean(p):9.2f} {np.mean(cv):8.2f} {np.mean(p)/max(np.mean(cv),1e-6):8.2f}")
    print("  -> compounding controlled if pred_err grows GENTLY with bounce-count (not exploding),")
    print("     and pred/cv stays well below 1 as bounces accumulate.")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 1 + len(examples), figsize=(4 + 3 * len(examples), 4.2))
    cs = sorted(c for c in by_count if len(by_count[c][0]) >= 3)
    ax[0].plot(cs, [np.mean(by_count[c][0]) for c in cs], "s-", color="tab:red", label="predicted")
    ax[0].plot(cs, [np.mean(by_count[c][1]) for c in cs], "^-", color="tab:gray", label="const-velocity")
    ax[0].set_xlabel("bounces traversed"); ax[0].set_ylabel("position error (sim units)")
    ax[0].set_title("compounding: error vs bounces"); ax[0].legend(fontsize=8); ax[0].set_xticks(cs)
    for j, (txy, pxy, cxy, bsteps) in enumerate(examples):
        a = ax[1 + j]
        a.plot(txy[:, 0], txy[:, 1], "o-", color="k", label="truth", ms=3)
        a.plot(pxy[:, 0], pxy[:, 1], "s--", color="tab:red", label="pred", ms=3)
        a.plot(cxy[:, 0], cxy[:, 1], "^:", color="tab:gray", label="const-vel", ms=3)
        for bstep in bsteps:
            a.scatter([txy[bstep, 0]], [txy[bstep, 1]], s=90, facecolors="none", edgecolors="blue", linewidths=1.5)
        a.invert_yaxis(); a.set_title(f"{len(bsteps)} bounces"); a.legend(fontsize=7)
    fig.suptitle("Phase-B multi-bounce (compounding) rollout — crutch, no fed frames")
    fig.tight_layout(); fig.savefig("data/bounce_phaseB_chain.png", dpi=110, bbox_inches="tight")
    print("saved data/bounce_phaseB_chain.png")


@torch.no_grad()
def oracle_v(ckpt, records_dir, K=8, cap=80):
    """Disambiguate content vs mechanism for the straight-segment drift.
    On STRAIGHT windows (no bounce), compare:
      free   : predictor rollout (ẑ += predictor(window))  -- the measured drift
      oracle : constant TRUE slot-velocity (ẑ += z1-z0, no predictor) -- perfect velocity
    If oracle tracks (drift vanishes) -> the slot's velocity was the problem = CONTENT.
    If oracle still drifts -> propagation/readout biased even with perfect velocity = MECHANISM.
    """
    dev = get_device()
    sd = torch.load(ckpt, map_location=dev); cfg = sd["config"]
    m = EntityJEPA(num_slots=cfg["num_slots"], d_slot=cfg["d_slot"], use_decoder=True,
                   pred_window=cfg["pred_window"], conditional=True,
                   n_dynamic=cfg.get("n_dynamic", 2),
                   locality_tau=cfg.get("locality_tau", 0.15),
                   motion_content=cfg.get("motion_content", False)).to(dev)
    m.load_state_dict(sd["model"], strict=False); m.eval()
    stride = cfg["stride"]; win = cfg["pred_window"]
    records = load_records(records_dir, 20)
    R = fit_ball_readout(m, records, dev, stride)
    is_bounce = lambda evs: any(e.endswith("bounce") or e.startswith("brick_hit") for e in evs)

    free_err, oracle_err, cv_err, tf_err = [], [], [], []
    n = 0
    for rec in records:
        frames, states = _replay_single_frames(rec)
        py = rec.config.get("paddle_y", 220.0)
        pos = np.stack([np.stack([_norm(st["ball"]["x"], st["ball"]["y"]),
                                  _norm(st["paddle"]["x"], py)]) for st in states])
        T = frames.shape[0] - 1
        for t0 in range(STACK * stride, T - K * stride, stride):
            ticks = [t0 + i * stride for i in range(K + 1)]
            # straight = NO bounce at ANY tick across the WHOLE span (incl. the seed
            # region) and the ball stays launched — so the seed velocity is valid
            # throughout and constant-velocity is genuinely exact.
            if any(is_bounce(states[t]["events"]) for t in range(t0 + 1, t0 + K * stride + 1)):
                continue
            if not all(states[t]["launched"] for t in range(t0, t0 + K * stride + 1)):
                continue
            n += 1
            if n > cap:
                break
            enc = [m.bind_cond(torch.from_numpy(_stack_at(frames, t, stride))[None].to(dev),
                               torch.from_numpy(pos[t])[None].to(dev)) for t in ticks]
            v0 = enc[1] - enc[0]                            # true seed slot velocity (2 encoder binds)
            acts = [torch.tensor([int(rec.actions[min(t, len(rec.actions) - 1)])], device=dev) for t in ticks]
            nseed = 1 if m.second_order else win
            vseed = (torch.from_numpy(pos[ticks[1]] - pos[ticks[0]])[None].to(dev)
                     if m.second_order else None)
            # free rollout (model.roll handles first-order windowed and second-order)
            free = [x[:, BALL_SLOT] for x in m.roll(enc[:nseed], acts, K, vseed=vseed, effector_slot=PADDLE_SLOT)]
            # oracle constant-true-velocity rollout (no predictor at all)
            z = enc[0]; orac = [enc[0][:, BALL_SLOT]]
            for i in range(K):
                z = z + v0; orac.append(z[:, BALL_SLOT])
            # teacher-forced (PREDICTOR + true velocity each step): for second-order,
            # re-ground v to the encoder velocity each step; for first-order, real-bind windows.
            if m.second_order:
                x = enc[0]; v = m.vel_seed(vseed); tf = [enc[0][:, BALL_SLOT]]
                for i in range(K):
                    v = (enc[i + 1] - enc[i]).detach()      # true velocity handed in each step
                    v = v + m.so_predictor(x, v, acts[i], effector_slot=PADDLE_SLOT)
                    x = x + v; tf.append(x[:, BALL_SLOT])
            else:
                tf = [enc[0][:, BALL_SLOT]] * win
                for i in range(K - win + 1):
                    rw = enc[i:i + win]
                    zt = rw[-1] + m.predictor(torch.stack(rw, 1), acts[win - 1 + i], effector_slot=PADDLE_SLOT)
                    tf.append(zt[:, BALL_SLOT])
            true_xy = np.array([[states[t]["ball"]["x"], states[t]["ball"]["y"]] for t in ticks])
            vb = np.array([states[t0]["ball"]["vx"], states[t0]["ball"]["vy"]])
            cv_xy = np.array([true_xy[0] + vb * (i * stride) for i in range(K + 1)])
            fe = np.linalg.norm(np.array([R(b.cpu().numpy())[0] for b in free]) - true_xy, axis=1)
            oe = np.linalg.norm(np.array([R(b.cpu().numpy())[0] for b in orac]) - true_xy, axis=1)
            te = np.linalg.norm(np.array([R(b.cpu().numpy())[0] for b in tf]) - true_xy, axis=1)
            ce = np.linalg.norm(cv_xy - true_xy, axis=1)
            free_err.append(fe[nseed:]); oracle_err.append(oe[nseed:]); cv_err.append(ce[nseed:])
            tf_err.append(te[nseed:])
        if n > cap:
            break
    free_err = np.concatenate(free_err); oracle_err = np.concatenate(oracle_err)
    cv_err = np.concatenate(cv_err); tf_err = np.concatenate(tf_err)
    print(f"\n{n} straight windows. Mean post-seed position error (sim units):")
    print(f"  free predictor rollout       : {free_err.mean():.2f}   (autoregressive — the drift)")
    print(f"  teacher-forced predictor     : {tf_err.mean():.2f}   <- PREDICTOR + true velocity each step")
    print(f"  oracle const-vel (no pred)   : {oracle_err.mean():.2f}   (slot space can propagate perfectly)")
    print(f"  constant-velocity (ref)      : {cv_err.mean():.2f}")
    # If the predictor, GIVEN true velocity each step, tracks (tf small) but the free
    # rollout drifts -> the velocity DEGRADES in the autoregressive window -> CONTENT.
    # If teacher-forced ALSO drifts -> the predictor is biased given true velocity -> MECHANISM.
    if tf_err.mean() < 0.5 * free_err.mean():
        print(f"  VERDICT: predictor is accurate GIVEN true velocity ({tf_err.mean():.2f}) but the free")
        print(f"           rollout drifts ({free_err.mean():.2f}) -> velocity DEGRADES in the autoregressive")
        print(f"           window -> CONTENT (lever 1: richer per-frame velocity to keep the window sharp).")
    else:
        print(f"  VERDICT: predictor drifts even with true velocity each step ({tf_err.mean():.2f}) ->")
        print(f"           MECHANISM (lever 2: predictor propagation / residual-integration bias).")


@torch.no_grad()
def audit_drift(ckpt, records_dir, K=8, cap=140):
    """Two free reads before choosing the velocity lever: SCALE vs COVERAGE, and HORIZON.
    On straight windows, collect free-rollout predicted slot-pairs, teacher-forced (encoder-
    window) predicted increments, encoder pairs, and true velocity, per rollout step."""
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score
    from sklearn.model_selection import train_test_split
    dev = get_device()
    sd = torch.load(ckpt, map_location=dev); cfg = sd["config"]
    m = EntityJEPA(num_slots=cfg["num_slots"], d_slot=cfg["d_slot"], use_decoder=True,
                   pred_window=cfg["pred_window"], conditional=True, n_dynamic=cfg.get("n_dynamic", 2),
                   locality_tau=cfg.get("locality_tau", 0.15),
                   motion_content=cfg.get("motion_content", False),
                   second_order=cfg.get("second_order", False),
                   direct_velocity=cfg.get("direct_velocity", False)).to(dev)
    m.load_state_dict(sd["model"], strict=False); m.eval()
    stride = cfg["stride"]; win = cfg["pred_window"]
    records = load_records(records_dir, 20)
    is_bounce = lambda evs: any(e.endswith("bounce") or e.startswith("brick_hit") for e in evs)

    # per-step: free pred pair, tf increment, true vel; + increment std accumulators
    free_pair = {k: [] for k in range(K + 1)}; vel_by = {k: [] for k in range(K + 1)}
    enc_pair_all, free_pair_all, vel_all = [], [], []
    enc_incr_norm, free_incr_norm = [], []
    n = 0
    for rec in records:
        frames, states = _replay_single_frames(rec)
        py = rec.config.get("paddle_y", 220.0)
        pos = np.stack([np.stack([_norm(st["ball"]["x"], st["ball"]["y"]),
                                  _norm(st["paddle"]["x"], py)]) for st in states])
        T = frames.shape[0] - 1
        for t0 in range(STACK * stride, T - K * stride, stride):
            ticks = [t0 + i * stride for i in range(K + 1)]
            if any(is_bounce(states[t]["events"]) for t in range(t0 + 1, t0 + K * stride + 1)): continue
            if not all(states[t]["launched"] for t in range(t0, t0 + K * stride + 1)): continue
            n += 1
            if n > cap: break
            enc = [m.bind_cond(torch.from_numpy(_stack_at(frames, t, stride))[None].to(dev),
                               torch.from_numpy(pos[t])[None].to(dev)) for t in ticks]
            acts = [torch.tensor([int(rec.actions[min(t, len(rec.actions) - 1)])], device=dev) for t in ticks]
            pred = m.roll(enc[:win], acts, K, effector_slot=PADDLE_SLOT)
            for i in range(win, K):
                fp = torch.cat([pred[i][:, BALL_SLOT], pred[i + 1][:, BALL_SLOT]], 1).cpu().numpy()[0]
                ep = torch.cat([enc[i][:, BALL_SLOT], enc[i + 1][:, BALL_SLOT]], 1).cpu().numpy()[0]
                tv = [states[ticks[i]]["ball"]["vx"], states[ticks[i]]["ball"]["vy"]]
                free_pair[i].append(fp); vel_by[i].append(tv)
                enc_pair_all.append(ep); free_pair_all.append(fp); vel_all.append(tv)
                enc_incr_norm.append(np.linalg.norm((enc[i + 1] - enc[i])[:, BALL_SLOT].cpu().numpy()))
                free_incr_norm.append(np.linalg.norm((pred[i + 1] - pred[i])[:, BALL_SLOT].cpu().numpy()))
        if n > cap: break

    enc_pair_all = np.array(enc_pair_all); free_pair_all = np.array(free_pair_all); vel_all = np.array(vel_all)
    def fit_apply(Xfit, yfit, Xtest, ytest):
        mu, s = Xfit.mean(0), Xfit.std(0); s[s < 1e-4] = 1
        R = Ridge(1.0).fit((Xfit - mu) / s, yfit)
        return r2_score(ytest, R.predict((np.clip(np.nan_to_num(Xtest), -50, 50) - mu) / s))
    Xtr, Xte, ytr, yte, ftr, fte = train_test_split(enc_pair_all, vel_all, free_pair_all, test_size=0.3, random_state=0)
    enc_self = fit_apply(Xtr, ytr, Xte, yte)
    pred_by_enc = fit_apply(Xtr, ytr, fte, yte)                  # encoder readout on predicted
    pred_fresh = fit_apply(ftr, ytr, fte, yte)                   # FRESH readout on predicted

    print(f"\n{n} straight windows. DRIFT AUDIT (training rollout horizon = n_steps {cfg.get('n_steps')}).")
    print(f"  SCALE: free-pred increment ‖·‖ {np.mean(free_incr_norm):.3f}  vs  encoder increment ‖·‖ {np.mean(enc_incr_norm):.3f}"
          f"   ratio {np.mean(free_incr_norm)/max(np.mean(enc_incr_norm),1e-6):.2f}")
    print(f"  SCALE vs COVERAGE: predicted velocity-readability  encoder-readout {pred_by_enc:.3f}  |  FRESH-readout {pred_fresh:.3f}  (ceiling {enc_self:.3f})")
    if pred_fresh > pred_by_enc + 0.2:
        print(f"    -> info IS in predicted slots but in a different basis/scale (fresh {pred_fresh:.2f} >> encoder {pred_by_enc:.2f}) = SCALE/BASIS")
    else:
        print(f"    -> fresh ≈ encoder, both low = COVERAGE (velocity info genuinely missing from predicted slots)")
    print(f"  HORIZON: velocity-readability (encoder-readout) vs rollout step:")
    for k in range(win, K):
        if len(free_pair[k]) > 20:
            r = fit_apply(Xtr, ytr, np.array(free_pair[k]), np.array(vel_by[k]))
            print(f"    step {k-win+1}: {r:.3f}", end="   ")
    print(f"\n    (train horizon supervises ~{cfg.get('n_steps')} steps; if readability is fine within it and rots beyond -> lengthen rollout)")


@torch.no_grad()
def velocity_reversal(ckpt, records_dir, K=6, cap=80):
    """Second-order bounce gate: does the CARRIED velocity v reverse correctly at the
    bounce (not just position bend by luck)? Map carried v -> 2D physical velocity via
    a readout fit on encoder slot-velocities, and compare the predicted velocity-change
    across the bounce to the true reversal (cosine + magnitude)."""
    from sklearn.linear_model import Ridge
    dev = get_device()
    sd = torch.load(ckpt, map_location=dev); cfg = sd["config"]
    m = EntityJEPA(num_slots=cfg["num_slots"], d_slot=cfg["d_slot"], use_decoder=True,
                   pred_window=cfg["pred_window"], conditional=True, n_dynamic=cfg.get("n_dynamic", 2),
                   locality_tau=cfg.get("locality_tau", 0.15),
                   motion_content=cfg.get("motion_content", False),
                   second_order=cfg.get("second_order", False)).to(dev)
    m.load_state_dict(sd["model"], strict=False); m.eval()
    if not m.second_order:
        print("velocity_reversal: model is not second-order (no carried v); skipping.")
        return
    stride = cfg["stride"]
    records = load_records(records_dir, 20)
    # fit readout: encoder ball slot-velocity (z[i]-z[i-1]) -> true 2D velocity
    Xv, Yv = [], []
    ds = PhaseBDataset(records, stride=stride, n_steps=1)
    from torch.utils.data import DataLoader
    for obs_seq, pos, actions, pb, pp, _bv, _bm, ball, paddle in DataLoader(ds, batch_size=128, shuffle=True):
        z0 = m.bind_cond(obs_seq[:, 0].to(dev), pos[:, 0].to(dev))[:, BALL_SLOT]
        z1 = m.bind_cond(obs_seq[:, 1].to(dev), pos[:, 1].to(dev))[:, BALL_SLOT]
        Xv.append((z1 - z0).cpu().numpy()); Yv.append(ball[:, 2:4].numpy())
        if sum(x.shape[0] for x in Xv) >= 6000:
            break
    Xv = np.clip(np.nan_to_num(np.concatenate(Xv)), -50, 50); Yv = np.concatenate(Yv)
    mu, sdv = Xv.mean(0), Xv.std(0); sdv[sdv < 1e-4] = 1
    velR = Ridge(1.0).fit((Xv - mu) / sdv, Yv)
    vmap = lambda v: velR.predict((np.clip(np.nan_to_num(v), -50, 50) - mu) / sdv)

    cosines, magratios, n = [], [], 0
    is_bounce = lambda evs: any(e.endswith("bounce") or e.startswith("brick_hit") for e in evs)
    for rec in records:
        for win in find_all_bounces(rec, stride, K):
            frames, pos, states, t0, tb, kind, axis = win
            n += 1
            if n > cap:
                break
            seed = [m.bind_cond(torch.from_numpy(_stack_at(frames, t0, stride))[None].to(dev),
                                torch.from_numpy(pos[t0])[None].to(dev))]
            acts = [torch.tensor([int(rec.actions[min(t0 + j * stride, len(rec.actions) - 1)])], device=dev)
                    for j in range(K + 1)]
            vseed = torch.from_numpy(pos[t0 + stride] - pos[t0])[None].to(dev)
            _, vs = m.roll(seed, acts, K, vseed=vseed, effector_slot=PADDLE_SLOT, return_v=True)
            bs = (tb - t0) // stride
            if bs < 1 or bs + 1 > K:
                continue
            vpred_b = vmap(vs[bs - 1][:, BALL_SLOT].cpu().numpy())[0]
            vpred_a = vmap(vs[bs + 1][:, BALL_SLOT].cpu().numpy())[0]
            sb, sa = states[t0 + (bs - 1) * stride]["ball"], states[t0 + (bs + 1) * stride]["ball"]
            vtrue_b = np.array([sb["vx"], sb["vy"]]); vtrue_a = np.array([sa["vx"], sa["vy"]])
            dpred = vpred_a - vpred_b; dtrue = vtrue_a - vtrue_b
            if np.linalg.norm(dtrue) < 0.5:
                continue
            cos = float(dpred @ dtrue / (np.linalg.norm(dpred) * np.linalg.norm(dtrue) + 1e-9))
            cosines.append(cos); magratios.append(np.linalg.norm(dpred) / (np.linalg.norm(dtrue) + 1e-9))
        if n > cap:
            break
    print(f"\n{len(cosines)} bounce windows. Post-bounce CARRIED-VELOCITY reversal:")
    print(f"  cosine(Δv_pred, Δv_true) = {np.mean(cosines):.3f}   (1=reverses in the right direction)")
    print(f"  |Δv_pred|/|Δv_true|      = {np.mean(magratios):.3f}   (1=right magnitude; <1 under-reverses)")
    ok = np.mean(cosines) > 0.5
    print(f"  VERDICT: carried velocity {'REVERSES correctly at the bounce' if ok else 'does NOT reverse correctly (bounce relies on luck)'}")


@torch.no_grad()
def predicted_consistency(ckpt, records_dir, K=8, cap=120):
    """Adjudicate the free-tf=3.93 autoregressive term. On STRAIGHT windows, roll
    the predictor (crutch) and compare PREDICTED ball-slots to ENCODER ball-slots
    (bind_cond of the real frames):
      (1) on-manifold drift: rel-MSE(predicted, encoder) per step. Grows => predicted
          slots leave the encoder manifold -> consistency-loss lever.
      (2) velocity-readability: fit a velocity readout on ENCODER slot-pairs, apply to
          PREDICTED slot-pairs. If pred R^2 << enc R^2 even when on-manifold ->
          residual/integration reformulation (fixes BOTH 3.93 and 1.35).
    """
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score
    from sklearn.model_selection import train_test_split
    dev = get_device()
    sd = torch.load(ckpt, map_location=dev); cfg = sd["config"]
    m = EntityJEPA(num_slots=cfg["num_slots"], d_slot=cfg["d_slot"], use_decoder=True,
                   pred_window=cfg["pred_window"], conditional=True,
                   n_dynamic=cfg.get("n_dynamic", 2),
                   locality_tau=cfg.get("locality_tau", 0.15),
                   motion_content=cfg.get("motion_content", False)).to(dev)
    m.load_state_dict(sd["model"], strict=False); m.eval()
    stride = cfg["stride"]; win = cfg["pred_window"]
    records = load_records(records_dir, 20)
    is_bounce = lambda evs: any(e.endswith("bounce") or e.startswith("brick_hit") for e in evs)

    relmse = [[] for _ in range(K + 1)]              # per-step rel-MSE on ball slot
    enc_pairs, pred_pairs, vel = [], [], []          # for the velocity-readability test
    n = 0
    for rec in records:
        frames, states = _replay_single_frames(rec)
        py = rec.config.get("paddle_y", 220.0)
        pos = np.stack([np.stack([_norm(st["ball"]["x"], st["ball"]["y"]),
                                  _norm(st["paddle"]["x"], py)]) for st in states])
        T = frames.shape[0] - 1
        for t0 in range(STACK * stride, T - K * stride, stride):
            ticks = [t0 + i * stride for i in range(K + 1)]
            if any(is_bounce(states[t]["events"]) for t in range(t0 + 1, t0 + K * stride + 1)):
                continue
            if not all(states[t]["launched"] for t in range(t0, t0 + K * stride + 1)):
                continue
            n += 1
            if n > cap:
                break
            enc = [m.bind_cond(torch.from_numpy(_stack_at(frames, t, stride))[None].to(dev),
                               torch.from_numpy(pos[t])[None].to(dev)) for t in ticks]
            nseed = 1 if m.second_order else win
            acts = [torch.tensor([int(rec.actions[min(t, len(rec.actions) - 1)])], device=dev) for t in ticks]
            vseed = (torch.from_numpy(pos[ticks[1]] - pos[ticks[0]])[None].to(dev)
                     if m.second_order else None)
            pred = m.roll(enc[:nseed], acts, K, vseed=vseed, effector_slot=PADDLE_SLOT)
            for i in range(win, K + 1):
                pb = pred[i][:, BALL_SLOT]; eb = enc[i][:, BALL_SLOT]
                relmse[i].append(((pb - eb) ** 2).sum().item() / max((eb ** 2).sum().item(), 1e-9))
            for i in range(win, K):
                enc_pairs.append(torch.cat([enc[i][:, BALL_SLOT], enc[i + 1][:, BALL_SLOT]], 1).cpu().numpy()[0])
                pred_pairs.append(torch.cat([pred[i][:, BALL_SLOT], pred[i + 1][:, BALL_SLOT]], 1).cpu().numpy()[0])
                vel.append([states[ticks[i]]["ball"]["vx"], states[ticks[i]]["ball"]["vy"]])
        if n > cap:
            break

    print(f"\n{n} straight windows. Predicted-slot consistency diagnostic:")
    print("  (1) ON-MANIFOLD drift — rel-MSE(predicted ball-slot vs encoder ball-slot) per step:")
    print("      " + "  ".join(f"k{i-win+1}:{np.mean(relmse[i]):.3f}" for i in range(win, K + 1)))
    enc_pairs = np.array(enc_pairs); pred_pairs = np.array(pred_pairs); vel = np.array(vel)
    Xtr, Xte, ytr, yte, ptr, pte = train_test_split(enc_pairs, vel, pred_pairs, test_size=0.3, random_state=0)
    mu, sd_ = Xtr.mean(0), Xtr.std(0); sd_[sd_ < 1e-4] = 1
    R = Ridge(1.0).fit((Xtr - mu) / sd_, ytr)
    enc_r2 = r2_score(yte, R.predict((Xte - mu) / sd_))
    pred_r2 = r2_score(yte, R.predict((pte - mu) / sd_))
    print(f"  (2) VELOCITY-READABILITY (same readout fit on encoder pairs):")
    print(f"      encoder slot-pairs  R^2 = {enc_r2:.3f}   (ceiling)")
    print(f"      predicted slot-pairs R^2 = {pred_r2:.3f}   (what the rollout actually feeds back)")
    drift = np.mean(relmse[K])
    print("  VERDICT:")
    if drift > 0.3:
        print(f"      predicted slots DRIFT off-manifold (rel-MSE k{K-win+1}={drift:.2f}) -> CONSISTENCY-LOSS lever (3.93).")
    elif pred_r2 < 0.7 * enc_r2:
        print(f"      ON-MANIFOLD but velocity-readability DROPS ({pred_r2:.2f} vs {enc_r2:.2f}) ->")
        print(f"      RESIDUAL/INTEGRATION reformulation (fixes BOTH 3.93 and 1.35 — the collapse-to-one outcome).")
    else:
        print(f"      on-manifold AND velocity readable -> drift is elsewhere; re-examine.")


def main(ckpt, records_dir, out, K=6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dev = get_device()
    sd = torch.load(ckpt, map_location=dev); cfg = sd["config"]
    m = EntityJEPA(num_slots=cfg["num_slots"], d_slot=cfg["d_slot"], use_decoder=True,
                   pred_window=cfg["pred_window"], conditional=True,
                   n_dynamic=cfg.get("n_dynamic", 2),
                   locality_tau=cfg.get("locality_tau", 0.15),
                   motion_content=cfg.get("motion_content", False)).to(dev)
    m.load_state_dict(sd["model"], strict=False); m.eval()
    stride = cfg["stride"]
    records = load_records(records_dir, 20)
    print(f"fitting ball-slot readout (stride={stride}) ...")
    R = fit_ball_readout(m, records, dev, stride)

    win = None
    for rec in records:
        win = replay_with_positions(rec, stride, K)
        if win is not None:
            chosen = rec; break
    if win is None:
        raise SystemExit("no bounce window found")
    frames, pos, states, t0, tb = win
    bounce_step = (tb - t0) // stride
    print(f"bounce window in {chosen.game_id}: t0={t0}, bounce tick {tb} (rollout step {bounce_step})")

    ball_slots = crutch_rollout(m, frames, pos, t0, chosen.actions, dev, stride, K)
    ticks = [t0 + i * stride for i in range(K + 1)]
    true_xy = np.array([[states[t]["ball"]["x"], states[t]["ball"]["y"]] for t in ticks])
    pred_xy = np.array([R(b)[0] for b in ball_slots])
    v0 = np.array([states[t0]["ball"]["vx"], states[t0]["ball"]["vy"]])
    cv_xy = np.array([true_xy[0] + v0 * (i * stride) for i in range(K + 1)])

    e_pred = np.linalg.norm(pred_xy - true_xy, axis=1)
    e_cv = np.linalg.norm(cv_xy - true_xy, axis=1)

    print(f"\n{'step':>4} {'tick':>5} {'true(x,y)':>14} {'pred err':>9} {'const-vel err':>13} {'seg':>9}")
    for i in range(K + 1):
        seg = "BOUNCE" if i == bounce_step else ("post" if i > bounce_step else "straight")
        print(f"{i:>4} {ticks[i]:>5} ({true_xy[i,0]:6.1f},{true_xy[i,1]:6.1f}) "
              f"{e_pred[i]:9.2f} {e_cv[i]:13.2f} {seg:>9}")

    # --- the decisive split: straight segments vs the bounce ---
    straight = [i for i in range(1, K + 1) if i < bounce_step]
    bounce_and_after = [i for i in range(1, K + 1) if i >= bounce_step]
    def mean(a, idx): return float(np.mean([a[i] for i in idx])) if idx else float("nan")
    print("\n--- segment analysis (the interaction lives at the bounce) ---")
    print(f"STRAIGHT (pre-bounce): pred {mean(e_pred,straight):.2f}  vs const-vel {mean(e_cv,straight):.2f}  "
          f"(both should be low — no interaction yet)")
    print(f"BOUNCE+AFTER         : pred {mean(e_pred,bounce_and_after):.2f}  vs const-vel {mean(e_cv,bounce_and_after):.2f}")
    if bounce_step <= K:
        print(f"  AT BOUNCE step {bounce_step}: pred {e_pred[bounce_step]:.2f}  vs const-vel {e_cv[bounce_step]:.2f}")
    learned = mean(e_pred, bounce_and_after) < 0.6 * mean(e_cv, bounce_and_after)
    verdict = ("BENDS at the bounce & beats const-velocity -> learned the interaction"
               if learned else "does NOT beat const-velocity at the bounce -> did not learn it")
    print(f"VERDICT: predicted {verdict}")

    # --- plots ---
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    ax[0].plot(true_xy[:, 0], true_xy[:, 1], "o-", color="k", label="ground-truth")
    ax[0].plot(pred_xy[:, 0], pred_xy[:, 1], "s--", color="tab:red", label="predicted (no fed frames)")
    ax[0].plot(cv_xy[:, 0], cv_xy[:, 1], "^:", color="tab:gray", label="constant-velocity")
    ax[0].scatter([true_xy[bounce_step, 0]], [true_xy[bounce_step, 1]], s=180,
                  facecolors="none", edgecolors="blue", linewidths=2, label="bounce")
    ax[0].invert_yaxis(); ax[0].set_title("ball trajectory through the bounce")
    ax[0].set_xlabel("x"); ax[0].set_ylabel("y"); ax[0].legend(fontsize=8)
    ax[1].plot(range(K + 1), e_pred, "s--", color="tab:red", label="predicted")
    ax[1].plot(range(K + 1), e_cv, "^:", color="tab:gray", label="constant-velocity")
    ax[1].axvline(bounce_step, color="blue", ls=":", label="bounce step")
    ax[1].set_title("position error vs rollout step"); ax[1].set_xlabel("step")
    ax[1].set_ylabel("err (sim units)"); ax[1].legend(fontsize=8)
    fig.suptitle(f"Phase-B crutch rollout — {chosen.game_id} (predicted propagates velocity, no fed frames)")
    fig.tight_layout(); os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight"); print(f"\nsaved {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="jepa/entity_jepa_phaseB1_posbind.pt")
    p.add_argument("--records", default="data/records,data/records_rand")
    p.add_argument("--out", default="data/bounce_phaseB.png")
    p.add_argument("--K", type=int, default=6)
    p.add_argument("--multi", action="store_true", help="multi-window decomposition analysis")
    p.add_argument("--chain", action="store_true", help="multi-bounce compounding rollout")
    p.add_argument("--oracle-v", action="store_true", help="content-vs-mechanism drift disambiguator")
    p.add_argument("--pred-consistency", action="store_true", help="predicted-slot on-manifold + velocity-readability")
    p.add_argument("--vel-reversal", action="store_true", help="post-bounce carried-velocity reversal (second-order)")
    p.add_argument("--audit", action="store_true", help="scale-vs-coverage + horizon drift audit")
    args = p.parse_args()
    if args.audit:
        audit_drift(args.ckpt, args.records)
    elif args.vel_reversal:
        velocity_reversal(args.ckpt, args.records)
    elif args.pred_consistency:
        predicted_consistency(args.ckpt, args.records)
    elif args.oracle_v:
        oracle_v(args.ckpt, args.records)
    elif args.chain:
        chain_rollout(args.ckpt, args.records, K=max(args.K, 12))
    elif args.multi:
        multi_window(args.ckpt, args.records, K=args.K)
    else:
        main(args.ckpt, args.records, args.out, K=args.K)
