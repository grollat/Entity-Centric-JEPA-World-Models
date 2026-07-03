"""
Seed-robustness Stage 2 — downstream propagation. Retrain the binder with a CANDIDATE seed (C1/C2) and
re-measure G-bind (slow-entity = opponent specialization) + G-pred (opponent beats CV), vs the C0-seed
baseline (opponent G-bind 0.889). Confirms the PERCEPTION gain (Stage 1) propagates to binding/prediction.

Short retrains (~2000 steps; gates are readable well before convergence). Frozen architecture; only the seed
SOURCE changes (game-general candidate). True state EVAL-ONLY (scoring).

    python -m seed_robustness.stage2 --cands C1,C2 --steps 2000
"""
from __future__ import annotations
import os, sys, time, json
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from jepa.models import EntityJEPA
from jepa.train import get_device
from sim import GAMES
from portability.seed_candidates import SeedCandidates
from portability.recipe_pong import (N_DYNAMIC, NUM_SLOTS, STACK, STRIDE, NSTEPS, TRANSP, _step, per_slot_rate)
from portability.pong_episodes import load_episodes, ENT_ORDER
from seed_robustness.run_candidates import global_calib, episode  # reuse

OUT = os.path.dirname(os.path.abspath(__file__))
W, H = 200.0, 240.0


def _seed_positions(sc, frames, acts, cand):
    """candidate seed: (T, N_DYNAMIC, 2) keypoints of the selected channels."""
    chans, kp = sc.select(frames, acts, N_DYNAMIC, cand)
    return kp[:, chans]


def _windows(sc, cand, n_eps, base):
    obs, pos, act, phi = [], [], [], []
    for f, ents, a in load_episodes(n_eps, base_seed=base, kind="mix"):
        if len(f) < STACK + NSTEPS * STRIDE + 2:
            continue
        fr = f.astype(np.float32) / 255.0
        sp = _seed_positions(sc, fr, a, cand)                    # (T,n_dyn,2)
        T = len(f) - 1
        for t in range(STACK, T - NSTEPS * STRIDE):
            os_ = np.stack([np.stack([fr[max(0, t + j * STRIDE - (STACK - 1 - k) * STRIDE)]
                                      for k in range(STACK)]) for j in range(NSTEPS + 1)])
            p = np.stack([sp[t + j * STRIDE] for j in range(NSTEPS + 1)])
            aa = np.array([a[min(t + j * STRIDE, len(a) - 1)] for j in range(NSTEPS)], np.int64)
            ph = np.stack([np.linalg.norm(sp[t + (j + 1) * STRIDE] - sp[t + j * STRIDE], axis=-1)
                           for j in range(NSTEPS)], 0)
            obs.append(os_); pos.append(p); act.append(aa); phi.append(ph)
    return (torch.tensor(np.array(obs), dtype=torch.float32), torch.tensor(np.array(pos), dtype=torch.float32),
            torch.tensor(np.array(act)), torch.tensor(np.array(phi), dtype=torch.float32))


def train(dev, sc, cand, steps):
    O, P, A, PH = _windows(sc, cand, n_eps=40, base=0)
    dl = DataLoader(TensorDataset(O, P, A, PH), batch_size=32, shuffle=True, drop_last=True)
    m = EntityJEPA(num_slots=NUM_SLOTS, d_slot=32, num_actions=4, in_frames=STACK, use_decoder=True,
                   pred_window=2, conditional=True, n_dynamic=N_DYNAMIC, motion_content=True).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=3e-4)
    lk = dict(lam_inv=25., lam_recon=50., lam_var=25., lam_cov=1., lam_rate=25., lam_incr=25.,
              gamma=1., motion_weight=500.)
    m.train(); it = 0; t0 = time.time()
    while it < steps:
        for o, p, a, ph in dl:
            log = _step(m, opt, o.to(dev), p.to(dev), a.to(dev), ph.to(dev), lk)
            if it % 400 == 0:
                print(f"  [{cand}] step {it} loss {log['loss']:.2f} ss {np.round(log['per_slot_std'],3).tolist()} ({time.time()-t0:.0f}s)", flush=True)
            it += 1
            if it >= steps:
                break
    return m


@torch.no_grad()
def evaluate(dev, sc, cand, m):
    OPP = ENT_ORDER.index("opponent")
    def bind(eps, base):
        Z, TR = [], []
        for f, ents, a in load_episodes(eps, base_seed=base, kind="mix"):
            fr = f.astype(np.float32) / 255.0; sp = _seed_positions(sc, fr, a, cand)
            for t in range(STACK, len(f) - 1):
                stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
                Z.append(m.bind_cond(torch.from_numpy(stk).float()[None].to(dev),
                         torch.from_numpy(sp[t].astype(np.float32))[None].to(dev))[0].cpu().numpy())
                TR.append(ents[t])
        return np.array(Z), np.array(TR)
    Z, TR = bind(12, 900)
    tn = np.stack([TR[:, :, 0] / W * 2 - 1, TR[:, :, 1] / H * 2 - 1], -1)
    def r2(z, y):
        Aa = np.hstack([z, np.ones((len(z), 1))]); c = np.linalg.lstsq(Aa, y, rcond=None)[0]
        return max(0., 1 - ((Aa @ c - y) ** 2).sum() / (((y - y.mean(0)) ** 2).sum() + 1e-9))
    R = np.array([[r2(Z[:, k], tn[:, e]) for e in range(len(ENT_ORDER))] for k in range(N_DYNAMIC)])
    from scipy.optimize import linear_sum_assignment
    ri, ci = linear_sum_assignment(-R); slot_ent = {int(s): int(e) for s, e in zip(ri, ci)}
    gbind = {ENT_ORDER[e]: float(R[s, e]) for s, e in slot_ent.items()}
    # G-pred opponent: slot-space predictor vs CV
    opp_slot = [s for s, e in slot_ent.items() if e == OPP][0]
    sp_, sc_ = [], []
    for f, ents, a in load_episodes(8, base_seed=950, kind="mix"):
        fr = f.astype(np.float32) / 255.0; sp = _seed_positions(sc, fr, a, cand); Ze = []
        for t in range(STACK, len(f) - 1):
            stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            Ze.append(m.bind_cond(torch.from_numpy(stk).float()[None].to(dev),
                      torch.from_numpy(sp[t].astype(np.float32))[None].to(dev))[0].cpu().numpy())
        Ze = np.array(Ze) if False else np.array(Ze)
        for j in range(1, len(Ze) - 1):
            win = torch.from_numpy(np.stack([Ze[j - 1], Ze[j]])).float()[None].to(dev)
            zhat = Ze[j] + m.predictor(win, torch.tensor([int(a[min(t, len(a) - 1)])]).to(dev), effector_slot=0)[0].cpu().numpy()
            zcv = Ze[j] + (Ze[j] - Ze[j - 1])
            sp_.append(np.linalg.norm(zhat[opp_slot] - Ze[j + 1][opp_slot]))
            sc_.append(np.linalg.norm(zcv[opp_slot] - Ze[j + 1][opp_slot]))
    gpred_opp = (float(np.median(sp_)), float(np.median(sc_)))
    return gbind, gpred_opp


def run(cands, steps):
    dev = get_device(); sc = SeedCandidates(dev, TRANSP, num_actions=4)
    res = {}
    for cand in cands:
        print(f"=== Stage 2: {cand} (train {steps}) ===", flush=True)
        m = train(dev, sc, cand, steps)
        torch.save({"model": m.state_dict(), "cand": cand},
                   os.path.join(OUT, f"model_{cand}.pt"))                 # save for the decorrelation check
        gbind, gpred = evaluate(dev, sc, cand, m)
        res[cand] = dict(gbind=gbind, gpred_opp=gpred)
        print(f"  [{cand}] G-bind {gbind}  | G-pred opponent slot {gpred[0]:.3f} vs CV {gpred[1]:.3f}", flush=True)
    print("\n==== STAGE 2 SUMMARY (vs C0-seed baseline: opponent G-bind 0.889) ====")
    for c in cands:
        g = res[c]["gbind"]; p = res[c]["gpred_opp"]
        print(f"  {c}: opponent G-bind {g.get('opponent',0):.3f}  ball {g.get('ball',0):.3f}  paddle {g.get('paddle',0):.3f}"
              f"  | opp G-pred {p[0]:.3f} vs CV {p[1]:.3f} ({'beats' if p[0]<p[1] else 'ties'})")
    open(os.path.join(OUT, "downstream.json"), "w").write(json.dumps(res, indent=2))
    print("saved seed_robustness/downstream.json")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--cands", default="C1,C2"); ap.add_argument("--steps", type=int, default=2000)
    a = ap.parse_args(); run(a.cands.split(","), a.steps)
