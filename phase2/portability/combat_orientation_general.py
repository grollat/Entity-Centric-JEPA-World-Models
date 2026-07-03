"""
Combat build-8: GENERAL orientation — keep orientation IN the slot (relational), bake a CV baseline into the
relational predictor, predict the deviation-from-CV residual. NO special action→Δo head. Tests whether the
relational predictor ALONE matches build-7's head at turn-onset (so a single game-general mechanism captures
smooth + self-caused + world-caused rotation), or whether the sparse action→Δθ signal is DROWNED in the
high-dim residual (⇒ the head's decoupling is genuinely necessary, kept as an additive efference-copy module).

Pre-registered gates (per seed band, vs CV, in o-tensor space — confound-free):
  • ONSET   — Δo-direction cosine at turn-onset: does relational-alone match the head (+0.55, 4/4)?
  • AGGREGATE— ties CV within ~0.02 (CV baseline should give this ~by construction).
  • ROLLOUT — multi-step orientation direction error vs CV over the horizon (the real value test; CV compounds
              the pre-turn angular velocity through the turn, the model should anticipate and stay bounded).
Weights from PIXEL ori / action-onset indicator only — never the oracle θ. Orientation decoded from the slot
via a hardened (well-conditioned) ridge readout.

    python -m portability.combat_orientation_general          # train + eval
    python -m portability.combat_orientation_general eval     # eval existing ckpt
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
from portability.combat_agency_endtoend import belief_and_ori, _player_slot, E2EDataset, NORM_A
from portability.combat_core import _model_general, STACK, STRIDE, N_DYNAMIC

HERE = os.path.dirname(os.path.abspath(__file__)); CKPT = os.path.join(HERE, "entity_jepa_combat_general.pt")
dev = cos.get_device(); seed = cos.cc._seed(dev)
cosfn = lambda u, v: float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v))) if np.linalg.norm(u) > 1e-6 and np.linalg.norm(v) > 1e-6 else np.nan


def _step_general(m, opt, obs, pos, act, phi, route, ori, lk, beta=12.0):
    """predictor now RETURNS cv + residual (CV baked in the model), so align trains the residual = deviation from
    CV. Weight by the noise-free ACTION-ONSET indicator w=1+β·1[rotate-action] — SAFE to be aggressive because the
    CV baseline already nails smooth frames (target residual≈0 there)."""
    Lp1 = obs.shape[1]; L = Lp1 - 1
    z = [m.bind_cond(obs[:, i], pos[:, i], ori=ori[:, i]) for i in range(Lp1)]; d = z[0].shape[-1]
    sig = (torch.stack(z, 1).detach()[:, 1:] - torch.stack(z, 1).detach()[:, :-1]).reshape(-1, *z[0].shape[1:]).std(0).clamp_min(1e-3)
    align = obs.new_zeros(()); incr = obs.new_zeros(()); wsum = obs.new_zeros(()); win = [z[0], z[1]]
    for i in range(2, Lp1):
        out = m.predictor(torch.stack(win, 1), act[:, i - 1], route=route[:, i - 1]); zhat = win[-1] + out
        a_i = (((zhat - z[i].detach()) / sig) ** 2).mean(dim=(1, 2))                       # (B,)
        c_i = (((out - (z[i].detach() - z[i - 1].detach())) / sig) ** 2).mean(dim=(1, 2))   # (B,)
        is_rot = ((act[:, i - 1] == LEFT) | (act[:, i - 1] == RIGHT)).float()              # (B,) noise-free onset
        w = 1.0 + beta * is_rot
        align = align + (w * a_i).sum(); incr = incr + (w * c_i).sum(); wsum = wsum + w.sum(); win = [win[1], zhat]
    align = align / wsum.clamp_min(1.0); incr = incr / wsum.clamp_min(1.0)
    recon = cos.motion_weighted_recon_loss(m.decoder(z[0])[0], obs[:, 0], lk["motion_weight"])
    var = cos.variance_loss_per_slot(z[0], lk["gamma"]); cov = cos.covariance_loss(z[0].reshape(-1, d))
    rate = sum(cos._per_slot_rate(z, phi, k, L) for k in range(N_DYNAMIC))
    total = (lk["lam_inv"] * align + lk["lam_recon"] * recon + lk["lam_var"] * var + lk["lam_cov"] * cov
             + lk["lam_rate"] * rate + lk["lam_incr"] * incr)
    opt.zero_grad(); total.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 10.0); opt.step()
    return {"loss": total.item(), "align": align.item(), "ss": z[0].detach().std(0).mean(-1).cpu().numpy()}


def train_general(steps=1800):
    ds = E2EDataset()
    print(f"build-8 general dataset: {len(ds)} windows (orientation IN slot, CV-baseline predictor, no head)", flush=True)
    dl = DataLoader(ds, batch_size=32, shuffle=True, drop_last=True); m = _model_general(dev)
    opt = torch.optim.Adam(m.parameters(), lr=3e-4)
    lk = dict(lam_inv=25., lam_recon=50., lam_var=25., lam_cov=1., lam_rate=25., lam_incr=25., gamma=1., motion_weight=500.)
    m.train(); it = 0; t0 = time.time()
    while it < steps:
        for o, p, a, ph, rt, ori in dl:
            log = _step_general(m, opt, o.to(dev), p.to(dev), a.to(dev), ph.to(dev), rt.to(dev), ori.to(dev), lk)
            if it % 300 == 0:
                print(f"  step {it} loss {log['loss']:.1f} align {log['align']:.2f} ss {np.round(log['ss'],3).tolist()} ({time.time()-t0:.0f}s)", flush=True)
            it += 1
            if it >= steps:
                break
    torch.save({"model": m.state_dict()}, CKPT); print(f"saved {CKPT} ({time.time()-t0:.0f}s)", flush=True)
    return m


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
def _fit_readout(m, calib_base, n_calib=8):
    """hardened slot→o ridge (lam scaled to feature energy so a low-variance band can't blow it up)."""
    Za, Oa = [], []
    for ep, (f, tanks, head, a, sh) in enumerate(ce.load_episodes(n_calib, calib_base, decorrelate=True, turn_rich=True)):
        if len(f) < STACK + 3:
            continue
        Z, idx, sp, ori, route = _bind(m, f, a, calib_base + ep); ps = _player_slot(sp, tanks)
        for j, t in enumerate(idx):
            Za.append(Z[j, ps[t]]); Oa.append(ori[t, ps[t]])
    Za = np.array(Za); Oa = np.array(Oa); A = np.hstack([Za, np.ones((len(Za), 1))])
    lam = max(1.0, 1e-2 * float(np.trace(A.T @ A) / A.shape[1]))
    oro = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Oa)
    return lambda zz: np.concatenate([zz, [1.0]]) @ oro


@torch.no_grad()
def eval_onset_aggregate(m, calib_base, test_base, n_test=16):
    do = _fit_readout(m, calib_base)
    m_on, c_on, m_all, c_all = [], [], [], []
    for ep, (f, tanks, head, a, sh) in enumerate(ce.load_episodes(n_test, test_base, decorrelate=True, turn_rich=True)):
        if len(f) < STACK + 4:
            continue
        Z, idx, sp, ori, route = _bind(m, f, a, test_base + ep); ps = _player_slot(sp, tanks)
        dthtrue = np.abs(np.concatenate([[0], np.diff(np.unwrap(head[:, 0]))]))
        for j in range(1, len(Z) - 1):
            t = idx[j]; s = ps[t]; act = int(a[min(t, len(a) - 1)])
            r = torch.from_numpy(route[min(t, len(route) - 1)]).float()[None].to(dev)
            win = torch.from_numpy(np.stack([Z[j - 1], Z[j]])).float()[None].to(dev)
            zt = Z[j] + m.predictor(win, torch.tensor([act]).to(dev), route=r)[0].cpu().numpy()
            model_do = do(zt[s]) - do(Z[j][s])                 # decoded predicted Δo (slot, relational)
            cv_do = ori[t, s] - ori[t - 1, s]                  # PIXEL CV (same baseline as build-7)
            true_do = ori[min(t + 1, len(ori) - 1), s] - ori[t, s]
            if np.linalg.norm(true_do) < 1e-4:
                continue
            mc = cosfn(model_do, true_do); cc = cosfn(cv_do, true_do)
            m_all.append(mc); c_all.append(cc)
            if (act in (LEFT, RIGHT)) and dthtrue[min(t, len(dthtrue) - 1)] <= 0.05:
                m_on.append(mc); c_on.append(cc)
    return dict(m_on=np.nanmedian(m_on), c_on=np.nanmedian(c_on), m_all=np.nanmedian(m_all), c_all=np.nanmedian(c_all), n_on=len(m_on))


@torch.no_grad()
def eval_rollout(m, calib_base, test_base, n_test=16, H=5):
    """multi-step orientation rollout: from each start, autoregress H strided steps feeding the action sequence,
    decode player-o each step, measure direction agreement cos(o_pred, o_true) vs cos(o_cv, o_true) per horizon.
    o renormalized to the NORM_A circle each step (the spec's CV-drift guard)."""
    do = _fit_readout(m, calib_base)
    mh = [[] for _ in range(H)]; ch = [[] for _ in range(H)]
    for ep, (f, tanks, head, a, sh) in enumerate(ce.load_episodes(n_test, test_base, decorrelate=True, turn_rich=True)):
        if len(f) < STACK + H + 3:
            continue
        Z, idx, sp, ori, route = _bind(m, f, a, test_base + ep); ps = _player_slot(sp, tanks)
        for j in range(1, len(Z) - H - 1):
            t0 = idx[j]; s = ps[t0]
            zc, zp = Z[j], Z[j - 1]                              # current, previous slot-sets
            o_cv0 = ori[t0, s]; dcv = ori[t0, s] - ori[t0 - 1, s]   # pixel CV term
            for k in range(H):
                tt = idx[min(j + k, len(idx) - 1)]
                r = torch.from_numpy(route[min(tt, len(route) - 1)]).float()[None].to(dev)
                win = torch.from_numpy(np.stack([zp, zc])).float()[None].to(dev)
                znext = zc + m.predictor(win, torch.tensor([int(a[min(tt, len(a) - 1)])]).to(dev), route=r)[0].cpu().numpy()
                zp, zc = zc, znext
                o_pred = do(zc[s]); n = np.linalg.norm(o_pred)
                if n > 1e-6:
                    o_pred = o_pred / n * NORM_A                 # renorm to NORM_A circle (CV-drift guard)
                o_cv = o_cv0 + (k + 1) * dcv
                o_true = ori[min(t0 + k + 1, len(ori) - 1), s]
                if np.linalg.norm(o_true) < 1e-4:
                    continue
                mh[k].append(cosfn(o_pred, o_true)); ch[k].append(cosfn(o_cv, o_true))
    return [(float(np.nanmedian(mh[k])), float(np.nanmedian(ch[k])), len(mh[k])) for k in range(H)]


def evaluate(m):
    bands = [(5000, 6000), (7000, 8000), (9000, 10000), (11000, 12000)]
    L = ["=" * 96, "BUILD-8 GENERAL ORIENTATION — relational predictor + CV baseline (NO head). Δo cosine vs CV.", "-" * 96,
         f"  {'calib/test':>13} | {'ONSET model':>11}{'CV':>7} | {'ALL model':>10}{'CV':>7} | {'n_on':>5}  verdict"]
    won = 0
    for cb, tb in bands:
        r = eval_onset_aggregate(m, cb, tb)
        win_on = r["m_on"] > r["c_on"]; win_all = r["m_all"] >= r["c_all"] - 0.03
        v = "matches head (onset+agg)" if (win_on and win_all) else ("onset only" if win_on else "NO onset win")
        won += int(win_on)
        L.append(f"  {f'{cb}/{tb}':>13} | {r['m_on']:>+11.2f}{r['c_on']:>+7.2f} | {r['m_all']:>+10.2f}{r['c_all']:>+7.2f} | {r['n_on']:>5}  {v}")
        print(L[-1], flush=True)
    L.append(f"  ONSET win on {won}/4 bands  (build-7 head: +0.55, 4/4)")
    L.append("-" * 96); L.append("  MULTI-STEP ROLLOUT — orientation direction cos(o_pred,o_true) vs cos(o_cv,o_true), band 11000/12000:")
    roll = eval_rollout(m, 11000, 12000)
    L.append(f"    {'horizon':>8}{'model':>9}{'CV':>8}{'n':>7}")
    for k, (mm, cc, n) in enumerate(roll):
        L.append(f"    {k+1:>8}{mm:>+9.2f}{cc:>+8.2f}{n:>7}")
    L.append("=" * 96)
    print("\n".join(L[len(bands)+4:]))
    with open(os.path.join(os.path.dirname(HERE), "results", "combat_general_ori.txt"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    np.savez(os.path.join(os.path.dirname(HERE), "results", "combat_general_ori.npz"),
             report="\n".join(L), rollout=np.array(roll))
    print("saved results/combat_general_ori.{txt,npz}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "eval":
        m = _model_general(dev); m.load_state_dict(torch.load(CKPT, map_location=dev)["model"]); m.eval()
    else:
        m = train_general(); m.eval()
    evaluate(m)
