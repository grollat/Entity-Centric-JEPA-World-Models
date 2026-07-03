"""
Combat build-6 β-sweep: the onset-weighted loss at β=50 made the model anticipate turn-onsets (Δo-direction
cosine +0.16 vs CV −0.10) but cost smooth-frame extrapolation (aggregate −0.01 vs CV +0.39). Sweep β to find a
balance where the model beats CV BOTH at onset AND aggregate. Scored confound-free in o-tensor space (no atan2/
axis-wrap): cosine(predicted Δo, true Δo), model vs CV, on turn-onset and all-moving frames. Dataset built once.

    python -m portability.combat_beta_sweep
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import torch
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from sim import LEFT, RIGHT
import portability.combat_orientation_state as cos
import portability.combat_episodes as ce
from portability.combat_redundancy import _render2x
import portability.combat_agency_endtoend as e2e
from portability.combat_agency_endtoend import belief_and_ori, _player_slot, _step_onset, E2EDataset
from portability.combat_core import STACK, STRIDE, N_DYNAMIC

HERE = os.path.dirname(os.path.abspath(__file__)); dev = cos.get_device(); seed = cos.cc._seed(dev)


def train_beta(ds, beta, steps=1800):
    dl = DataLoader(ds, batch_size=32, shuffle=True, drop_last=True); m = cos._model(dev)
    opt = torch.optim.Adam(m.parameters(), lr=3e-4)
    lk = dict(lam_inv=25., lam_recon=50., lam_var=25., lam_cov=1., lam_rate=25., lam_incr=25., gamma=1., motion_weight=500.)
    m.train(); it = 0; t0 = time.time()
    while it < steps:
        for o, p, a, ph, rt, ori in dl:
            _step_onset(m, opt, o.to(dev), p.to(dev), a.to(dev), ph.to(dev), rt.to(dev), ori.to(dev), lk, beta)
            it += 1
            if it >= steps:
                break
    print(f"  β={beta}: trained {steps} ({time.time()-t0:.0f}s)", flush=True); return m


@torch.no_grad()
def _bind(m, f, a, ep):
    fr = f.astype(np.float32) / 255.0; sp = seed.seed_positions(fr, a, N_DYNAMIC); g2 = _render2x(ep, a)
    route, ori, P = belief_and_ori(sp, g2, a); idx = list(range(STACK, len(f) - 1)); Z = []
    for t in idx:
        stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
        Z.append(m.bind_cond(torch.from_numpy(stk).float()[None].to(dev), torch.from_numpy(sp[t]).float()[None].to(dev),
                 ori=torch.from_numpy(ori[t]).float()[None].to(dev))[0].cpu().numpy())
    return np.array(Z), np.array(idx), sp, ori, route


@torch.no_grad()
def eval_onset_dir(m):
    cosfn = lambda u, v: float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v))) if np.linalg.norm(u) > 1e-6 and np.linalg.norm(v) > 1e-6 else np.nan
    Za, Oa = [], []
    for ep, (f, tanks, head, a, sh) in enumerate(ce.load_episodes(8, 5000, decorrelate=True, turn_rich=True)):
        if len(f) < STACK + 3:
            continue
        Z, idx, sp, ori, route = _bind(m, f, a, 5000 + ep); ps = _player_slot(sp, tanks)
        for j, t in enumerate(idx):
            Za.append(Z[j, ps[t]]); Oa.append(ori[t, ps[t]])
    Za = np.array(Za); Oa = np.array(Oa); A = np.hstack([Za, np.ones((len(Za), 1))])
    oro = np.linalg.solve(A.T @ A + np.eye(A.shape[1]), A.T @ Oa); do = lambda z: np.concatenate([z, [1.]]) @ oro
    m_on, c_on, m_all, c_all = [], [], [], []
    for ep, (f, tanks, head, a, sh) in enumerate(ce.load_episodes(16, 6000, decorrelate=True, turn_rich=True)):
        if len(f) < STACK + 4:
            continue
        Z, idx, sp, ori, route = _bind(m, f, a, 6000 + ep); ps = _player_slot(sp, tanks)
        dthtrue = np.abs(np.concatenate([[0], np.diff(np.unwrap(head[:, 0]))]))
        for j in range(1, len(Z) - 1):
            t = idx[j]; r = torch.from_numpy(route[min(t, len(route) - 1)]).float()[None].to(dev)
            win = torch.from_numpy(np.stack([Z[j - 1], Z[j]])).float()[None].to(dev)
            zt = Z[j] + m.predictor(win, torch.tensor([int(a[min(t, len(a) - 1)])]).to(dev), route=r)[0].cpu().numpy()
            true_do = ori[min(t + 1, len(ori) - 1), ps[t]] - ori[t, ps[t]]
            if np.linalg.norm(true_do) < 1e-4:
                continue
            mc = cosfn(do(zt[ps[t]]) - do(Z[j][ps[t]]), true_do); cc = cosfn(do(Z[j][ps[t]]) - do(Z[j - 1][ps[t]]), true_do)
            m_all.append(mc); c_all.append(cc)
            if (a[min(t, len(a) - 1)] in (LEFT, RIGHT)) and dthtrue[min(t, len(dthtrue) - 1)] <= 0.05:
                m_on.append(mc); c_on.append(cc)
    return dict(m_on=np.nanmedian(m_on), c_on=np.nanmedian(c_on), m_all=np.nanmedian(m_all), c_all=np.nanmedian(c_all), n_on=len(m_on))


def run():
    print("building turn-rich dataset once...", flush=True); ds = E2EDataset()
    rows = []
    for beta in [10, 20, 30]:
        m = train_beta(ds, beta); torch.save({"model": m.state_dict()}, os.path.join(HERE, f"e2e_b{beta}.pt"))
        r = eval_onset_dir(m); rows.append((beta, r))
        print(f"  β={beta}: ONSET model {r['m_on']:+.2f} vs CV {r['c_on']:+.2f} (n{r['n_on']}) | ALL model {r['m_all']:+.2f} vs CV {r['c_all']:+.2f}", flush=True)
    # also the existing β=50 model
    m50 = cos._model(dev); m50.load_state_dict(torch.load(e2e.CKPT, map_location=dev)["model"]); m50.eval()
    r50 = eval_onset_dir(m50); rows.append((50, r50))
    L = ["=" * 96, "COMBAT β-SWEEP — onset-weighted loss balance (o-tensor Δo-direction cosine, model vs CV)", "-" * 96,
         f"  {'β':>4}{'ONSET model':>14}{'ONSET CV':>10}{'ALL model':>12}{'ALL CV':>9}   verdict"]
    for beta, r in rows:
        win_on = r["m_on"] > r["c_on"]; win_all = r["m_all"] >= r["c_all"] - 0.05
        v = "BEATS CV both" if (win_on and win_all) else ("onset-only" if win_on else "no onset win")
        L.append(f"  {beta:>4}{r['m_on']:>+14.2f}{r['c_on']:>+10.2f}{r['m_all']:>+12.2f}{r['c_all']:>+9.2f}   {v}")
    L.append("=" * 96); print("\n".join(L))
    rd = os.path.join(os.path.dirname(HERE), "results")
    import json
    np.savez(os.path.join(rd, "combat_beta_sweep.npz"), rows=json.dumps([(b, {k: float(v) for k, v in r.items()}) for b, r in rows]), report="\n".join(L))
    print("saved results/combat_beta_sweep.npz")


if __name__ == "__main__":
    run()
