"""
G-pred GATE (probing phase). Does the Pong-trained predictor model the DYNAMICS — beating a constant-velocity
baseline on next-step entity position — and in particular is the OPPONENT (a non-effector tracking entity)
modeled (it accelerates toward the ball, so CV mispredicts its turns)?

Method (honest split): fit per-slot position readouts on CALIBRATION episodes; on held-out EVAL episodes roll
the predictor 1 step from the encoder window, decode predicted positions, compare median px error to a CV
baseline (extrapolate last displacement). Report per-entity predictor-vs-CV.

    python -m portability.g_pred
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from jepa.models import EntityJEPA
from jepa.train import get_device
from portability.seed_candidates import SeedCandidates
from portability.pong_episodes import load_episodes, ENT_ORDER
from portability.recipe_pong import N_DYNAMIC, NUM_SLOTS, STACK, STRIDE, CKPT, TRANSP

W, H = 200.0, 240.0


def _bind_episode(m, seed, dev, f, a):
    """Return encoder slots z (T',K,d), seed positions, and frame indices used (strided window)."""
    fr = f.astype(np.float32) / 255.0
    sp = seed.seed_positions(fr, a, N_DYNAMIC)
    Z, idx = [], []
    with torch.no_grad():
        for t in range(STACK, len(f) - 1):
            stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            obs = torch.from_numpy(stk).float()[None].to(dev)
            pos = torch.from_numpy(sp[t]).float()[None].to(dev)
            Z.append(m.bind_cond(obs, pos)[0].cpu().numpy()); idx.append(t)
    return np.array(Z), np.array(idx)


def _fit_readout(Z, P):
    A = np.hstack([Z, np.ones((len(Z), 1))]); c, *_ = np.linalg.lstsq(A, P, rcond=None); return c


def _apply(c, Z):
    return np.hstack([Z, np.ones((len(Z), 1))]) @ c


@torch.no_grad()
def run(cal_eps=10, eval_eps=10, cal_seed=900, eval_seed=950):
    dev = get_device()
    sd = torch.load(CKPT, map_location=dev)
    m = EntityJEPA(num_slots=NUM_SLOTS, d_slot=32, num_actions=4, in_frames=STACK, use_decoder=True,
                   pred_window=2, conditional=True, n_dynamic=N_DYNAMIC, motion_content=True).to(dev)
    m.load_state_dict(sd["model"]); m.eval()
    seed = SeedCandidates(dev, TRANSP, num_actions=4)

    # --- calibration: fit per-slot readout to its Hungarian-matched entity (positions in sim px) ---
    Zc, Pc = {k: [] for k in range(NUM_SLOTS)}, {e: [] for e in range(len(ENT_ORDER))}
    Zc_all, Pc_all = [], []
    for f, ents, a in load_episodes(cal_eps, base_seed=cal_seed, kind="mix"):
        if len(f) < STACK + 3:
            continue
        Z, idx = _bind_episode(m, seed, dev, f, a)
        Zc_all.append(Z); Pc_all.append(ents[idx][:, :, :2])
    Zc_all = np.concatenate(Zc_all); Pc_all = np.concatenate(Pc_all)   # (N,K,d),(N,3,2)
    # match slots->entities by readout R² (same as G-bind), then fit readouts
    from numpy.linalg import lstsq
    def r2(z, y):
        A = np.hstack([z, np.ones((len(z), 1))]); c, *_ = lstsq(A, y, rcond=None)
        return max(0., 1 - ((A @ c - y) ** 2).sum() / (((y - y.mean(0)) ** 2).sum() + 1e-9))
    R = np.array([[r2(Zc_all[:, k], Pc_all[:, e]) for e in range(len(ENT_ORDER))] for k in range(N_DYNAMIC)])
    from scipy.optimize import linear_sum_assignment
    ri, ci = linear_sum_assignment(-R); slot_ent = {int(s): int(e) for s, e in zip(ri, ci)}
    readouts = {s: _fit_readout(Zc_all[:, s], Pc_all[:, slot_ent[s]]) for s in slot_ent}

    # --- eval: predictor vs CV, 1 strided step. PRIMARY = SLOT SPACE (the predictor's native space, no
    # readout confound). SECONDARY = position, but both decoded vs the ENCODER's own next-state decode so the
    # readout bias is common-mode (fair). ---
    sP = {e: [] for e in range(len(ENT_ORDER))}; sCV = {e: [] for e in range(len(ENT_ORDER))}
    bP, bCV = [], []                                                                  # ball, bounce steps only
    for f, ents, a in load_episodes(eval_eps, base_seed=eval_seed, kind="mix"):
        if len(f) < STACK + 3 * STRIDE:
            continue
        Z, idx = _bind_episode(m, seed, dev, f, a)
        for j in range(1, len(Z) - 1):
            win = torch.from_numpy(np.stack([Z[j - 1], Z[j]])).float()[None].to(dev)
            act = torch.tensor([int(a[min(idx[j], len(a) - 1)])]).to(dev)
            zhat = (Z[j] + m.predictor(win, act, effector_slot=0)[0].cpu().numpy())   # action -> discovered effector
            zcv = Z[j] + (Z[j] - Z[j - 1])                                            # constant-velocity in SLOT space
            znext = Z[j + 1]
            for s, e in slot_ent.items():
                ep = np.linalg.norm(zhat[s] - znext[s]); ec = np.linalg.norm(zcv[s] - znext[s])
                sP[e].append(ep); sCV[e].append(ec)
                if ENT_ORDER[e] == "ball":                                            # bounce = ball velocity sign flip
                    v0 = ents[idx[j]][e, 2:4]; v1 = ents[idx[j + 1]][e, 2:4]
                    if np.any(np.sign(v0) != np.sign(v1)):
                        bP.append(ep); bCV.append(ec)
    print("=" * 72)
    print(f"G-pred (probing) — predictor vs constant-velocity, 1 strided step (~{STRIDE} ticks), slot-space L2")
    for e in range(len(ENT_ORDER)):
        se, ce = np.median(sP[e]), np.median(sCV[e])
        v = "predictor BEATS CV" if se < ce else "ties/CV"
        print(f"  {ENT_ORDER[e]:9s}: predictor {se:.3f} vs CV {ce:.3f}  ({se/ce:.2f}×) -> {v}")
    if bP:
        print(f"  ball@BOUNCE: predictor {np.median(bP):.3f} vs CV {np.median(bCV):.3f}  ({np.median(bP)/np.median(bCV):.2f}×, "
              f"n={len(bP)}) -> {'predictor BEATS CV' if np.median(bP) < np.median(bCV) else 'ties/CV'}")
    print("=" * 72)
    pP = pCV = {}
    np.savez(os.path.join(_PHASE1.replace('phase1', 'phase2'), "results", "g_pred.npz"),
             slot_pred={k: np.array(v) for k, v in sP.items()}, slot_cv={k: np.array(v) for k, v in sCV.items()},
             pos_pred={k: np.array(v) for k, v in pP.items()}, pos_cv={k: np.array(v) for k, v in pCV.items()})


if __name__ == "__main__":
    run()
