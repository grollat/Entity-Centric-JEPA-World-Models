"""
Combat build-9: the head OWNS a dedicated orientation sub-channel (last 2 slot dims); the relational predictor
READS it (heading→position coupling) but does NOT write it (masked). Trained end-to-end with scheduled sampling
so the head is robust to its own running o at rollout. Sidesteps build-8's failure (orientation read directly
from the channel, never by differencing a noisy readout) and lets the predictor LEARN to use heading.

Evaluated at the TRAINING stride (stride-3, turn-spanning horizons — fixing the Stage-0 1-frame confound):
  • STAGE 1 — orientation rollout: cos(head-integrated o, true pixel o) vs CV over the horizon (does the head keep
    orientation accurate through rollout — the write-back win).
  • STAGE 2 — position rollout, ABLATION: predictor heading-AWARE vs heading-BLIND (orientation dims zeroed in the
    predictor input) vs CV. If aware < blind ⇒ the predictor uses heading for position (the feed-forward prize).

    python -m portability.combat_subchannel          # train + eval
    python -m portability.combat_subchannel eval     # eval existing ckpt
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
from portability.combat_agency_endtoend import belief_and_ori, _player_slot, NORM_A, E2EDataset
from portability.combat_core import _model_subchan, STACK, STRIDE, N_DYNAMIC

HERE = os.path.dirname(os.path.abspath(__file__)); CKPT = os.path.join(HERE, "entity_jepa_combat_subchan.pt")
dev = cos.get_device(); seed = cos.cc._seed(dev); W, H = 200.0, 240.0
cosfn = lambda u, v: float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v))) if np.linalg.norm(u) > 1e-6 and np.linalg.norm(v) > 1e-6 else np.nan
ND = N_DYNAMIC


def _ridge(X, Y):
    A = np.hstack([X, np.ones((len(X), 1))]); lam = max(1.0, 1e-2 * float(np.trace(A.T @ A) / A.shape[1]))
    return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Y)


def _step_subchan(m, opt, obs, pos, act, phi, route, ori, lk, beta=12.0, ss_p=0.5):
    """one align loss supervises BOTH: position dims ← predictor, orientation sub-channel ← head-integrated o.
    Scheduled sampling: with prob ss_p feed the head its own running o (rollout regime), else the pixel read."""
    Lp1 = obs.shape[1]; L = Lp1 - 1
    z = [m.bind_cond(obs[:, i], pos[:, i], ori=ori[:, i]) for i in range(Lp1)]; d = z[0].shape[-1]
    sig = (torch.stack(z, 1).detach()[:, 1:] - torch.stack(z, 1).detach()[:, :-1]).reshape(-1, *z[0].shape[1:]).std(0).clamp_min(1e-3)
    align = obs.new_zeros(()); wsum = obs.new_zeros(()); win = [z[0], z[1]]
    o_int = ori[:, 1].clone(); run_do = torch.zeros_like(o_int)               # running orientation + velocity
    for i in range(2, Lp1):
        out = m.predictor(torch.stack(win, 1), act[:, i - 1], route=route[:, i - 1])
        mask = out.new_ones(out.shape); mask[:, :ND, -2:] = 0.0               # predictor does NOT write orientation
        zhat = win[-1] + out * mask
        use_run = bool(torch.rand(()) < ss_p)
        o_in = o_int if use_run else ori[:, i - 1]
        dprev = run_do if use_run else (ori[:, i - 1] - ori[:, i - 2])
        do = m.predict_ori(o_in, act[:, i - 1], route=route[:, i - 1], do_prev=dprev)[:, :ND]
        o_int = o_in + do; run_do = do
        zhat = m.write_ori(zhat, o_int)                                       # head writes the sub-channel
        a_i = (((zhat - z[i].detach()) / sig) ** 2).mean(dim=(1, 2))
        w = 1.0 + beta * ((act[:, i - 1] == LEFT) | (act[:, i - 1] == RIGHT)).float()
        align = align + (w * a_i).sum(); wsum = wsum + w.sum(); win = [win[1], zhat]
    align = align / wsum.clamp_min(1.0)
    recon = cos.motion_weighted_recon_loss(m.decoder(z[0])[0], obs[:, 0], lk["motion_weight"])
    var = cos.variance_loss_per_slot(z[0], lk["gamma"]); cov = cos.covariance_loss(z[0].reshape(-1, d))
    rate = sum(cos._per_slot_rate(z, phi, k, L) for k in range(ND))
    total = lk["lam_inv"] * align + lk["lam_recon"] * recon + lk["lam_var"] * var + lk["lam_cov"] * cov + lk["lam_rate"] * rate
    opt.zero_grad(); total.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 10.0); opt.step()
    return {"loss": total.item(), "align": align.item(), "ss": z[0].detach().std(0).mean(-1).cpu().numpy()}


def train_subchan(steps=1800):
    ds = E2EDataset()
    print(f"build-9 sub-channel dataset: {len(ds)} windows (head owns orientation dims, predictor reads them)", flush=True)
    dl = DataLoader(ds, batch_size=32, shuffle=True, drop_last=True); m = _model_subchan(dev)
    opt = torch.optim.Adam(m.parameters(), lr=3e-4)
    lk = dict(lam_inv=25., lam_recon=50., lam_var=25., lam_cov=1., lam_rate=25., gamma=1., motion_weight=500.)
    m.train(); it = 0; t0 = time.time()
    while it < steps:
        for o, p, a, ph, rt, ori in dl:
            ss_p = min(0.6, it / steps)                                       # ramp scheduled-sampling
            log = _step_subchan(m, opt, o.to(dev), p.to(dev), a.to(dev), ph.to(dev), rt.to(dev), ori.to(dev), lk, ss_p=ss_p)
            if it % 300 == 0:
                print(f"  step {it} loss {log['loss']:.1f} align {log['align']:.2f} ss {np.round(log['ss'],3).tolist()} (ss_p {ss_p:.2f}, {time.time()-t0:.0f}s)", flush=True)
            it += 1
            if it >= steps:
                break
    torch.save({"model": m.state_dict()}, CKPT); print(f"saved {CKPT} ({time.time()-t0:.0f}s)", flush=True)
    return m


@torch.no_grad()
def _bind_strided(m, f, a, ep):
    """bind at STRIDE-spaced frames (matches training): returns Z (T,K,d), strided sim-frame indices, sp, ori, route."""
    fr = f.astype(np.float32) / 255.0; sp = seed.seed_positions(fr, a, N_DYNAMIC); g2 = _render2x(ep, a)
    route, ori, P = belief_and_ori(sp, g2, a)
    ts = list(range(STACK, len(f) - 1, STRIDE)); Z = []
    for t in ts:
        stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
        Z.append(m.bind_cond(torch.from_numpy(stk).float()[None].to(dev), torch.from_numpy(sp[t]).float()[None].to(dev),
                 ori=torch.from_numpy(ori[t]).float()[None].to(dev))[0].cpu().numpy())
    return np.array(Z), np.array(ts), sp, ori, route


@torch.no_grad()
def evaluate(m, calib_base=11000, test_base=12000, Hroll=4):
    # position readout (strided slots → player sim-position)
    Za, Pa = [], []
    for ep, (f, tanks, head, a, sh) in enumerate(ce.load_episodes(8, calib_base, decorrelate=True, turn_rich=True)):
        if len(f) < STACK + 3:
            continue
        Z, ts, sp, ori, route = _bind_strided(m, f, a, calib_base + ep); ps = _player_slot(sp, tanks)
        for k, t in enumerate(ts):
            Za.append(Z[k, ps[t]]); Pa.append(tanks[t, 0, :2])
    pro = _ridge(np.array(Za), np.array(Pa)); dp = lambda z: np.concatenate([z, [1.0]]) @ pro
    oril = [[] for _ in range(Hroll)]; ocv = [[] for _ in range(Hroll)]                    # orientation cos
    paw = [[] for _ in range(Hroll)]; pbl = [[] for _ in range(Hroll)]; pcv = [[] for _ in range(Hroll)]  # position err
    for ep, (f, tanks, head, a, sh) in enumerate(ce.load_episodes(16, test_base, decorrelate=True, turn_rich=True)):
        if len(f) < STACK + (Hroll + 2) * STRIDE:
            continue
        Z, ts, sp, ori, route = _bind_strided(m, f, a, test_base + ep); ps = _player_slot(sp, tanks)
        for k0 in range(1, len(ts) - Hroll - 1):
            t0 = ts[k0]; s = ps[t0]
            # ---- orientation rollout (head-integrated) + position rollout (heading-aware vs blind) ----
            for blind, store in ((False, paw), (True, pbl)):
                zp, zc = Z[k0 - 1].copy(), Z[k0].copy()
                o_int = ori[t0, :ND].copy(); run_do = ori[t0, :ND] - ori[ts[k0 - 1], :ND]
                for h in range(Hroll):
                    th = ts[min(k0 + h, len(ts) - 1)]; act = int(a[min(th, len(a) - 1)])
                    r = torch.from_numpy(route[min(th, len(route) - 1)]).float()[None].to(dev)
                    zp_in, zc_in = zp.copy(), zc.copy()
                    if blind:                                                  # hide heading from the predictor
                        zp_in[:ND, -2:] = 0.0; zc_in[:ND, -2:] = 0.0
                    win = torch.from_numpy(np.stack([zp_in, zc_in])).float()[None].to(dev)
                    out = m.predictor(win, torch.tensor([act]).to(dev), route=r)[0].cpu().numpy()
                    out[:ND, -2:] = 0.0; zn = zc + out                          # predictor doesn't write orientation
                    do = m.predict_ori(torch.from_numpy(o_int).float()[None].to(dev), torch.tensor([act]).to(dev), route=r,
                                       do_prev=torch.from_numpy(run_do).float()[None].to(dev))[0, :ND].cpu().numpy()
                    o_int = o_int + do; run_do = do
                    zn[:ND, -2:] = o_int                                        # write-back
                    p = dp(zn[s]); tp = tanks[min(t0 + (h + 1) * STRIDE, len(tanks) - 1), 0, :2]
                    store[h].append(np.hypot(p[0] - tp[0], p[1] - tp[1]))
                    if not blind:                                              # orientation accuracy (once)
                        ot = ori[min(t0 + (h + 1) * STRIDE, len(ori) - 1), s]
                        if np.linalg.norm(ot) > 1e-4:
                            oril[h].append(cosfn(o_int[s], ot))
                    zp, zc = zc, zn
            # CV position
            v = tanks[t0, 0, :2] - tanks[ts[k0 - 1], 0, :2]
            for h in range(Hroll):
                pv = tanks[t0, 0, :2] + (h + 1) * v; tp = tanks[min(t0 + (h + 1) * STRIDE, len(tanks) - 1), 0, :2]
                pcv[h].append(np.hypot(pv[0] - tp[0], pv[1] - tp[1]))
            # CV orientation
            dv = ori[t0, s] - ori[ts[k0 - 1], s]
            for h in range(Hroll):
                ot = ori[min(t0 + (h + 1) * STRIDE, len(ori) - 1), s]
                if np.linalg.norm(ot) > 1e-4:
                    ocv[h].append(cosfn(ori[t0, s] + (h + 1) * dv, ot))
    L = ["=" * 92, "BUILD-9 SUB-CHANNEL — head owns orientation dims; eval at stride-%d, turn-spanning horizons" % STRIDE, "-" * 92,
         "[Stage 1] ORIENTATION rollout — cos(head o, true o) vs cos(CV o, true o):",
         "   h:   " + "".join(f"{h+1:>8}" for h in range(Hroll)),
         "   head:" + "".join(f"{np.nanmedian(oril[h]):>+8.2f}" for h in range(Hroll)),
         "   CV:  " + "".join(f"{np.nanmedian(ocv[h]):>+8.2f}" for h in range(Hroll)),
         "-" * 92, "[Stage 2] POSITION rollout error (px) — heading-AWARE vs heading-BLIND vs CV (ablation):",
         "   h:    " + "".join(f"{h+1:>8}" for h in range(Hroll)),
         "   aware:" + "".join(f"{np.median(paw[h]):>8.1f}" for h in range(Hroll)),
         "   blind:" + "".join(f"{np.median(pbl[h]):>8.1f}" for h in range(Hroll)),
         "   CV:   " + "".join(f"{np.median(pcv[h]):>8.1f}" for h in range(Hroll))]
    daw = np.mean([np.median(pbl[h]) - np.median(paw[h]) for h in range(Hroll)])
    L.append(f"   → heading helps position? aware beats blind by mean {daw:+.1f}px "
             f"({'YES — feed-forward prize real' if daw > 1.0 else 'NO — predictor ignores heading for position'})")
    L.append("=" * 92)
    print("\n".join(L))
    np.savez(os.path.join(os.path.dirname(HERE), "results", "combat_headslot.npz"), report="\n".join(L),
             ori_head=np.array([np.nanmedian(oril[h]) for h in range(Hroll)]),
             ori_cv=np.array([np.nanmedian(ocv[h]) for h in range(Hroll)]),
             pos_aware=np.array([np.median(paw[h]) for h in range(Hroll)]),
             pos_blind=np.array([np.median(pbl[h]) for h in range(Hroll)]),
             pos_cv=np.array([np.median(pcv[h]) for h in range(Hroll)]))
    print("saved results/combat_headslot.npz")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "eval":
        m = _model_subchan(dev); m.load_state_dict(torch.load(CKPT, map_location=dev)["model"]); m.eval()
    else:
        m = train_subchan(); m.eval()
    evaluate(m)
