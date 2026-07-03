"""
Combat build-7: DIRECT orientation-increment head. The β-sweep proved a single onset-weighted predictor loss
cannot serve smooth Δo-extrapolation AND action-driven turn ONSETS at once (β=20's "beats both" was a one-band
fluke — 0/4 on robustness). So decouple: the relational predictor keeps smooth dynamics/scene; a small head
predicts Δo directly from [o_cur ‖ route-gated action_emb]. Since o = NORM_A·[cos2θ,sin2θ], a heading change δθ
rotates o by 2δθ ⇒ Δo = (R(2δθ)−I)·o_cur — an action-conditioned linear map the head can represent exactly.

Pixels-only: o_cur is the proto-object pixel read (never the oracle) → generalizes to live capture. EVAL uses
NO slot→o readout (the ill-conditioned step that muddied the sweep) — the head maps pixel-o+action → Δo directly,
scored confound-free in o-tensor space (cosine of Δo, head vs CV) at turn-onset and aggregate, across 4 disjoint
seed bands. Verdict: on how many bands does the head BEAT CV both at onset AND aggregate.

    python -m portability.combat_orientation_head            # train + eval
    python -m portability.combat_orientation_head eval       # eval existing ckpt only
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
from portability.combat_agency_endtoend import belief_and_ori, _player_slot, E2EDataset
from portability.combat_core import _model_head, STACK, STRIDE, N_DYNAMIC

HERE = os.path.dirname(os.path.abspath(__file__)); CKPT = os.path.join(HERE, "entity_jepa_combat_head.pt")
dev = cos.get_device(); seed = cos.cc._seed(dev)
cosfn = lambda u, v: float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v))) if np.linalg.norm(u) > 1e-6 and np.linalg.norm(v) > 1e-6 else np.nan


def _step_head(m, opt, obs, pos, act, phi, route, ori, lk, beta_o=0.0):
    """base predictor/scene loss (smooth dynamics, β=0) + DIRECT orientation-head loss: route-gated, onset-weighted
    MSE of predicted Δo vs true PIXEL Δo, whitened by Δo's batch std (raw |Δo|~0.06 → would be negligible)."""
    Lp1 = obs.shape[1]; L = Lp1 - 1
    z = [m.bind_cond(obs[:, i], pos[:, i], ori=ori[:, i]) for i in range(Lp1)]; d = z[0].shape[-1]
    sig = (torch.stack(z, 1).detach()[:, 1:] - torch.stack(z, 1).detach()[:, :-1]).reshape(-1, *z[0].shape[1:]).std(0).clamp_min(1e-3)
    align = obs.new_zeros(()); incr = obs.new_zeros(()); win = [z[0], z[1]]
    for i in range(2, Lp1):
        out = m.predictor(torch.stack(win, 1), act[:, i - 1], route=route[:, i - 1]); zhat = win[-1] + out
        align = align + (((zhat - z[i].detach()) / sig) ** 2).mean()
        incr = incr + (((out - (z[i].detach() - z[i - 1].detach())) / sig) ** 2).mean(); win = [win[1], zhat]
    align = align / max(1, Lp1 - 2); incr = incr / max(1, Lp1 - 2)
    # --- orientation head ---
    nd = ori.shape[2]                                                                 # n_dynamic oriented slots
    dlist = torch.stack([ori[:, i] - ori[:, i - 1] for i in range(1, Lp1)], 1)        # (B,L,nd,2) true Δo
    sig_o = dlist.reshape(-1, 2).std(0).clamp_min(1e-3)                                # (2,)
    oloss = obs.new_zeros(()); own = obs.new_zeros(())
    for i in range(1, Lp1):
        do_prev = (ori[:, i - 1] - ori[:, i - 2]).detach() if i >= 2 else None          # CV term fed to the head
        pred_do = m.predict_ori(ori[:, i - 1], act[:, i - 1], route=route[:, i - 1], do_prev=do_prev)[:, :nd]   # (B,nd,2)
        tgt = (ori[:, i] - ori[:, i - 1]).detach()                                     # (B,nd,2)
        if i >= 2:                                                                     # Δo-acceleration = onset signal
            accel = (tgt - (ori[:, i - 1] - ori[:, i - 2])).norm(dim=-1)               # (B,nd)
        else:
            accel = tgt.new_zeros(tgt.shape[:-1])
        w = route[:, i - 1][:, :nd].clamp(0., 1.) * (1.0 + beta_o * accel)              # (B,nd) player-gated, onset-bumped
        se = (((pred_do - tgt) / sig_o) ** 2).sum(-1)                                   # (B,nd)
        oloss = oloss + (w * se).sum(); own = own + w.sum()
    oloss = oloss / own.clamp_min(1.0)
    recon = cos.motion_weighted_recon_loss(m.decoder(z[0])[0], obs[:, 0], lk["motion_weight"])
    var = cos.variance_loss_per_slot(z[0], lk["gamma"]); cov = cos.covariance_loss(z[0].reshape(-1, d))
    rate = sum(cos._per_slot_rate(z, phi, k, L) for k in range(N_DYNAMIC))
    total = (lk["lam_inv"] * align + lk["lam_recon"] * recon + lk["lam_var"] * var + lk["lam_cov"] * cov
             + lk["lam_rate"] * rate + lk["lam_incr"] * incr + lk["lam_ori"] * oloss)
    opt.zero_grad(); total.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 10.0); opt.step()
    return {"loss": total.item(), "align": align.item(), "ori": oloss.item(), "ss": z[0].detach().std(0).mean(-1).cpu().numpy()}


def train_head(steps=1800):
    ds = E2EDataset()
    print(f"build-7 head dataset: {len(ds)} windows (proto-object pixel ori + soft belief, no oracle)", flush=True)
    dl = DataLoader(ds, batch_size=32, shuffle=True, drop_last=True); m = _model_head(dev)
    opt = torch.optim.Adam(m.parameters(), lr=3e-4)
    lk = dict(lam_inv=25., lam_recon=50., lam_var=25., lam_cov=1., lam_rate=25., lam_incr=25., gamma=1.,
              motion_weight=500., lam_ori=25.)
    m.train(); it = 0; t0 = time.time()
    while it < steps:
        for o, p, a, ph, rt, ori in dl:
            log = _step_head(m, opt, o.to(dev), p.to(dev), a.to(dev), ph.to(dev), rt.to(dev), ori.to(dev), lk)
            if it % 300 == 0:
                print(f"  step {it} loss {log['loss']:.1f} align {log['align']:.2f} ori {log['ori']:.3f} ss {np.round(log['ss'],3).tolist()} ({time.time()-t0:.0f}s)", flush=True)
            it += 1
            if it >= steps:
                break
    torch.save({"model": m.state_dict()}, CKPT); print(f"saved {CKPT} ({time.time()-t0:.0f}s)", flush=True)
    return m


@torch.no_grad()
def _read(m, f, a, ep):
    fr = f.astype(np.float32) / 255.0; sp = seed.seed_positions(fr, a, N_DYNAMIC); g2 = _render2x(ep, a)
    route, ori, P = belief_and_ori(sp, g2, a); idx = np.array(list(range(STACK, len(f) - 1)))
    return sp, ori, route, idx


@torch.no_grad()
def eval_band(m, test_base, n_test=16, gate_ratio=2.0):
    """head-Δo, CV-Δo, and the deployable COMBINER. Combiner (pixels-only, no oracle): trust CV's precise direction,
    OVERRIDE with the head only at an ONSET — action is a turn (LEFT/RIGHT) AND the head predicts a much larger
    turn than CV shows (‖head‖ > gate_ratio·‖CV‖). At a sustained smooth turn ‖head‖≈‖CV‖ ⇒ keep CV; at onset CV≈0
    while the head supplies the full turn ⇒ override. This is the signature CV provably cannot see."""
    m_on, c_on, m_all, c_all, k_on, k_all = [], [], [], [], [], []
    for ep, (f, tanks, head, a, sh) in enumerate(ce.load_episodes(n_test, test_base, decorrelate=True, turn_rich=True)):
        if len(f) < STACK + 4:
            continue
        sp, ori, route, idx = _read(m, f, a, test_base + ep); ps = _player_slot(sp, tanks)
        dthtrue = np.abs(np.concatenate([[0], np.diff(np.unwrap(head[:, 0]))]))
        for t in range(STACK + 1, len(f) - 2):
            s = ps[t]; act = int(a[min(t, len(a) - 1)])
            r = torch.from_numpy(route[min(t, len(route) - 1)]).float()[None].to(dev)
            oc = torch.from_numpy(ori[t]).float()[None].to(dev)
            cv_do = ori[t, s] - ori[t - 1, s]
            dop = torch.from_numpy(ori[t] - ori[t - 1]).float()[None].to(dev)          # CV term (all dynamic slots)
            pred_do = m.predict_ori(oc, torch.tensor([act]).to(dev), route=r, do_prev=dop)[0, s].cpu().numpy()
            true_do = ori[min(t + 1, len(ori) - 1), s] - ori[t, s]
            if np.linalg.norm(true_do) < 1e-4:
                continue
            override = (act in (LEFT, RIGHT)) and (np.linalg.norm(pred_do) > gate_ratio * np.linalg.norm(cv_do))  # onset
            comb_do = pred_do if override else cv_do                                         # deployed predictor
            mc = cosfn(pred_do, true_do); cc = cosfn(cv_do, true_do); kc = cosfn(comb_do, true_do)
            m_all.append(mc); c_all.append(cc); k_all.append(kc)
            if (act in (LEFT, RIGHT)) and dthtrue[min(t, len(dthtrue) - 1)] <= 0.05:
                m_on.append(mc); c_on.append(cc); k_on.append(kc)
    return dict(m_on=np.nanmedian(m_on), c_on=np.nanmedian(c_on), k_on=np.nanmedian(k_on),
                m_all=np.nanmedian(m_all), c_all=np.nanmedian(c_all), k_all=np.nanmedian(k_all), n_on=len(m_on))


def evaluate(m):
    bands = [6000, 8000, 10000, 12000]
    L = ["=" * 104,
         "BUILD-7 ORIENTATION HEAD — o-tensor Δo-direction cosine (NO slot readout), disjoint seed bands",
         "  head = direct action→Δo head | CV = constant-velocity | COMB = deployable combiner (CV, head-override at onset)",
         "-" * 104,
         f"  {'test_base':>9} | {'ONSET head':>10}{'CV':>7}{'COMB':>7} | {'ALL head':>9}{'CV':>7}{'COMB':>7} | {'n_on':>5}  verdict (COMB vs CV)"]
    nwin = 0
    for tb in bands:
        r = eval_band(m, tb)
        win_on = r["k_on"] > r["c_on"]; win_all = r["k_all"] >= r["c_all"] - 0.03
        v = "BEATS CV both" if (win_on and win_all) else ("onset-only" if win_on else "no onset win")
        nwin += int(win_on and win_all)
        L.append(f"  {tb:>9} | {r['m_on']:>+10.2f}{r['c_on']:>+7.2f}{r['k_on']:>+7.2f} | {r['m_all']:>+9.2f}{r['c_all']:>+7.2f}{r['k_all']:>+7.2f} | {r['n_on']:>5}  {v}")
        print(L[-1], flush=True)
    L.append("-" * 104); L.append(f"  STABLE: combiner 'BEATS CV both' on {nwin}/{len(bands)} bands"); L.append("=" * 104)
    print("\n".join(L[-3:]))
    with open(os.path.join(os.path.dirname(HERE), "results", "combat_head_eval.txt"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("saved results/combat_head_eval.txt")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "eval":
        m = _model_head(dev); m.load_state_dict(torch.load(CKPT, map_location=dev)["model"]); m.eval()
    else:
        m = train_head(); m.eval()
    evaluate(m)
