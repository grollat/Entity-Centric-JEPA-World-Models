"""
β=20 robustness re-eval: the single-sweep result flagged β=20 as "BEATS CV both", but it was a lone non-monotonic
peak on ONE seed band (calib 5000 / test 6000, n_on=163). Before declaring combat's rotation-onset capability
solved, re-run the SAME confound-free eval (o-tensor Δo-direction cosine, model vs CV, onset & aggregate) on the
β=20 checkpoint across several disjoint calib/test seed bands. If "BEATS CV both" holds on most bands → stable;
if it flips band-to-band → the sweep peak was noise and we move to the dedicated orientation head.

    python -m portability.combat_beta20_robust
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from sim import LEFT, RIGHT
import portability.combat_orientation_state as cos
import portability.combat_episodes as ce
from portability.combat_redundancy import _render2x
from portability.combat_agency_endtoend import belief_and_ori, _player_slot
from portability.combat_core import STACK, STRIDE, N_DYNAMIC

HERE = os.path.dirname(os.path.abspath(__file__)); dev = cos.get_device(); seed = cos.cc._seed(dev)
cosfn = lambda u, v: float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v))) if np.linalg.norm(u) > 1e-6 and np.linalg.norm(v) > 1e-6 else np.nan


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
def eval_band(m, calib_base, test_base, n_calib=8, n_test=16):
    Za, Oa = [], []
    for ep, (f, tanks, head, a, sh) in enumerate(ce.load_episodes(n_calib, calib_base, decorrelate=True, turn_rich=True)):
        if len(f) < STACK + 3:
            continue
        Z, idx, sp, ori, route = _bind(m, f, a, calib_base + ep); ps = _player_slot(sp, tanks)
        for j, t in enumerate(idx):
            Za.append(Z[j, ps[t]]); Oa.append(ori[t, ps[t]])
    Za = np.array(Za); Oa = np.array(Oa); A = np.hstack([Za, np.ones((len(Za), 1))])
    # ridge lam scaled to feature energy so the readout stays well-conditioned (the sweep's lam=1 overflowed
    # on low-variance slot bands → garbage readout; same readout used for model & CV so the comparison stays fair)
    lam = max(1.0, 1e-2 * float(np.trace(A.T @ A) / A.shape[1]))
    oro = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Oa); do = lambda z: np.concatenate([z, [1.]]) @ oro
    m_on, c_on, m_all, c_all = [], [], [], []
    for ep, (f, tanks, head, a, sh) in enumerate(ce.load_episodes(n_test, test_base, decorrelate=True, turn_rich=True)):
        if len(f) < STACK + 4:
            continue
        Z, idx, sp, ori, route = _bind(m, f, a, test_base + ep); ps = _player_slot(sp, tanks)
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
    m = cos._model(dev); m.load_state_dict(torch.load(os.path.join(HERE, "e2e_b20.pt"), map_location=dev)["model"]); m.eval()
    bands = [(5000, 6000), (7000, 8000), (9000, 10000), (11000, 12000)]
    L = ["=" * 92, "β=20 ROBUSTNESS — same eval, disjoint seed bands (o-tensor Δo cosine, model vs CV)", "-" * 92,
         f"  {'calib/test':>14}{'ONSET m':>10}{'ONSET CV':>10}{'ALL m':>9}{'ALL CV':>9}{'n_on':>6}   verdict"]
    nb = 0; nwin = 0
    for cb, tb in bands:
        r = eval_band(m, cb, tb); nb += 1
        win_on = r["m_on"] > r["c_on"]; win_all = r["m_all"] >= r["c_all"] - 0.05
        v = "BEATS CV both" if (win_on and win_all) else ("onset-only" if win_on else "no onset win")
        if win_on and win_all:
            nwin += 1
        L.append(f"  {f'{cb}/{tb}':>14}{r['m_on']:>+10.2f}{r['c_on']:>+10.2f}{r['m_all']:>+9.2f}{r['c_all']:>+9.2f}{r['n_on']:>6}   {v}")
        print(L[-1], flush=True)
    L.append("-" * 92); L.append(f"  STABLE: 'BEATS CV both' on {nwin}/{nb} bands"); L.append("=" * 92)
    print("\n".join(L[-3:]))
    rd = os.path.join(os.path.dirname(HERE), "results")
    with open(os.path.join(rd, "combat_beta20_robust.txt"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("saved results/combat_beta20_robust.txt")


if __name__ == "__main__":
    run()
