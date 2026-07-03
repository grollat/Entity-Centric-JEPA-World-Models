"""
Combat build-3 — soft identity + belief-routed action (REDUNDANCY). In-thesis fix for BOTH the swap blocker
(don't hard-commit identity) AND the agency-blindness the 56%-correct hard seed caused (the action was noise →
the predictor learned to ignore it). Soft belief P(slot=player) from OBSERVED action↔(translation, rotation)
agency; inject the action ∝ belief (efference copy by belief); retrain so the action becomes a reliable signal
and the model finally USES agency. The decisive gate: after retrain, player error under true-action must beat
NOOP (the model uses the action) — without it, redundancy is hollow.

    python -m portability.combat_redundancy --train --gate
"""
from __future__ import annotations
import os, sys, time, json
import numpy as np
import torch
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from jepa.models import covariance_loss, motion_weighted_recon_loss, rate_loss, variance_loss_per_slot
from jepa.train import get_device
from sim import CombatCore, Renderer, LEFT, RIGHT, UP, DOWN, NOOP
from sim.combat import CombatConfig
import portability.combat_core as cc
from portability.combat_core import (CombatDataset, _model, _per_slot_rate, _seed,
                                     STACK, STRIDE, NSTEPS, NUM_SLOTS, N_DYNAMIC, NUM_ACTIONS, W, H)
from portability.combat_episodes import load_episodes, TANKS
from portability.combat_foveation_sweep import theta_seq
from portability.fused_seed import FusedTrackerSeed
from portability.separation_gate import _r2

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "entity_jepa_combat_redund.pt")
FOV = 2.0; RES = int(round(84 * FOV)); N_BELIEF = 15; TEMP = 0.2

# REDUNDANCY needs WELL-LOCALIZED slots (the C2 seed gives ss~0.001 → ill-conditioned readout that blows up the
# rollout); the build-1 fused seed localizes both tanks at 0.37× patch (ss~0.05). Belief-routing then supplies the
# identity the fused seed lacks. So bind on the fused seed for this build.
cc._seed = lambda dev: FusedTrackerSeed(dev, cc.TRANSP, num_actions=cc.NUM_ACTIONS, max_tracks=4)


def _render2x(seed, acts, decorrelate=True):
    g = CombatCore(CombatConfig(opp_independent=True) if decorrelate else None); g.reset(int(seed))
    r = Renderer(g, RES, RES, grayscale=True); out = []
    for a in acts:
        out.append(r.render().copy()); g.step(int(a))
    return np.array(out, np.uint8)


def compute_belief(sp, f2, acts, N=N_BELIEF, temp=TEMP):
    """P(slot=player) per frame over the 2 dynamic slots, from OBSERVED action↔(translation, rotation) agency.
    rotation = 2× foveated motion-masked moments Δθ; translation = slot displacement. softmax (belief, not commit:
    flattens when ambiguous). Returns route (T, NUM_SLOTS) with P on slots 0,1; zeros elsewhere."""
    T = len(acts); sgn = np.array([{LEFT: -1, RIGHT: 1}.get(int(a), 0) for a in acts], float)
    trans = np.array([1.0 if int(a) in (UP, DOWN) else 0.0 for a in acts])
    score = np.zeros((T, 2))
    for s in range(2):
        pos_sim = np.stack([(sp[:, s, 0] + 1) / 2 * W, (sp[:, s, 1] + 1) / 2 * H], 1)
        dth = theta_seq(f2, pos_sim, RES, RES, "moments")
        disp = np.concatenate([[0], np.linalg.norm(np.diff(sp[:, s], axis=0), axis=1)])
        for t in range(T):
            lo = max(0, t - N); rc = tc = 0.0
            d, a = dth[lo:t + 1], sgn[lo:t + 1]; m = ~np.isnan(d)
            if m.sum() > 5 and np.std(a[m]) > 1e-6 and np.std(d[m]) > 1e-6:
                rc = np.corrcoef(d[m], a[m])[0, 1]
            dd, tp = disp[lo:t + 1], trans[lo:t + 1]
            if len(dd) > 5 and np.std(dd) > 1e-6 and np.std(tp) > 1e-6:
                tc = np.corrcoef(dd, tp)[0, 1]
            score[t, s] = np.nan_to_num(rc) + np.nan_to_num(tc)
    e = np.exp((score - score.max(1, keepdims=True)) / temp); P = e / e.sum(1, keepdims=True)
    route = np.zeros((T, NUM_SLOTS), np.float32); route[:, 0] = P[:, 0]; route[:, 1] = P[:, 1]
    return route


class RedundancyDataset(CombatDataset):
    def __init__(self, dev, n_eps=50, base=0):
        super().__init__(dev, n_eps, base)
        self.route = []
        for ep in range(len(self.frames)):
            f2 = _render2x(base + ep, self.acts[ep])
            self.route.append(compute_belief(self.sp[ep], f2, self.acts[ep]))
        print(f"redundancy dataset: belief computed for {len(self.frames)} eps "
              f"(mean max-P {np.mean([r[:, :2].max(1).mean() for r in self.route]):.2f})", flush=True)

    def __getitem__(self, i):
        obs, pos, act, phi = super().__getitem__(i)
        ep, t = self.index[i]; s, L = STRIDE, NSTEPS
        route = np.stack([self.route[ep][min(t + j * s, len(self.route[ep]) - 1)] for j in range(L + 1)])
        return obs, pos, act, phi, torch.from_numpy(route).float()


def _step_route(m, opt, obs, pos, act, phi, route, lk):
    Lp1 = obs.shape[1]; L = Lp1 - 1
    z = [m.bind_cond(obs[:, i], pos[:, i]) for i in range(Lp1)]; d = z[0].shape[-1]
    sig = (torch.stack(z, 1).detach()[:, 1:] - torch.stack(z, 1).detach()[:, :-1]).reshape(-1, *z[0].shape[1:]).std(0).clamp_min(1e-3)
    align = obs.new_zeros(()); incr = obs.new_zeros(()); win = [z[0], z[1]]
    for i in range(2, Lp1):
        out = m.predictor(torch.stack(win, 1), act[:, i - 1], route=route[:, i - 1])   # BELIEF-ROUTED action
        zhat = win[-1] + out
        align = align + (((zhat - z[i].detach()) / sig) ** 2).mean()
        incr = incr + (((out - (z[i].detach() - z[i - 1].detach())) / sig) ** 2).mean(); win = [win[1], zhat]
    align = align / max(1, Lp1 - 2); incr = incr / max(1, Lp1 - 2)
    recon = motion_weighted_recon_loss(m.decoder(z[0])[0], obs[:, 0], lk["motion_weight"])
    var = variance_loss_per_slot(z[0], lk["gamma"]); cov = covariance_loss(z[0].reshape(-1, d))
    rate = sum(_per_slot_rate(z, phi, k, L) for k in range(N_DYNAMIC))
    total = (lk["lam_inv"] * align + lk["lam_recon"] * recon + lk["lam_var"] * var + lk["lam_cov"] * cov
             + lk["lam_rate"] * rate + lk["lam_incr"] * incr)
    opt.zero_grad(); total.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 10.0); opt.step()
    return {"loss": total.item(), "align": align.item(), "ss": z[0].detach().std(0).mean(-1).cpu().numpy()}


def train(steps=2000):
    dev = get_device(); ds = RedundancyDataset(dev, n_eps=50)
    print(f"combat redundancy: {len(ds)} windows; soft belief-routed action", flush=True)
    dl = DataLoader(ds, batch_size=32, shuffle=True, drop_last=True); m = _model(dev)
    opt = torch.optim.Adam(m.parameters(), lr=3e-4)
    lk = dict(lam_inv=25., lam_recon=50., lam_var=25., lam_cov=1., lam_rate=25., lam_incr=25., gamma=1., motion_weight=500.)
    m.train(); it = 0; t0 = time.time()
    while it < steps:
        for o, p, a, ph, rt in dl:
            log = _step_route(m, opt, o.to(dev), p.to(dev), a.to(dev), ph.to(dev), rt.to(dev), lk)
            if it % 250 == 0:
                print(f"  step {it} loss {log['loss']:.2f} align {log['align']:.2f} ss {np.round(log['ss'],3).tolist()} ({time.time()-t0:.0f}s)", flush=True)
            it += 1
            if it >= steps:
                break
    torch.save({"model": m.state_dict()}, CKPT); print(f"saved {CKPT}", flush=True)


# ----------------------------------------------------------------- the DECISIVE gate: does the model USE agency?
@torch.no_grad()
def _bind_ep(m, seed, dev, f, a):
    fr = f.astype(np.float32) / 255.0; sp = seed.seed_positions(fr, a, N_DYNAMIC)
    Z, idx = [], []
    for t in range(STACK, len(f) - 1):
        stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
        Z.append(m.bind_cond(torch.from_numpy(stk).float()[None].to(dev),
                             torch.from_numpy(sp[t]).float()[None].to(dev))[0].cpu().numpy()); idx.append(t)
    return np.array(Z), np.array(idx), sp


@torch.no_grad()
def agency_use_gate(ckpt, mode="belief", n_eps=20, base=4100):
    """player-tank 1-step prediction error under TRUE-action vs NOOP vs CV. The model USES agency iff true-action
    clearly beats NOOP and CV. mode='hard' routes one-hot@slot0 (how the baseline was trained); 'belief' routes
    by the soft P(slot=player)."""
    dev = get_device(); m = _model(dev); m.load_state_dict(torch.load(ckpt, map_location=dev)["model"]); m.eval()
    seed = cc._seed(dev)
    # readout on calibration (slot->matched tank)
    Za, Pa = [], []
    for f, tanks, head, a, sh in load_episodes(10, base - 100, decorrelate=True):
        if len(f) < STACK + 3:
            continue
        Z, idx, _ = _bind_ep(m, seed, dev, f, a); Za.append(Z); Pa.append(tanks[idx])
    Za = np.concatenate(Za); Pa = np.concatenate(Pa)
    R = np.array([[_r2(Za[:, s], Pa[:, e]) for e in range(2)] for s in range(N_DYNAMIC)])
    from scipy.optimize import linear_sum_assignment
    ri, ci = linear_sum_assignment(-R); s2e = {int(s): int(e) for s, e in zip(ri, ci)}
    pslot = [s for s, e in s2e.items() if e == 0][0]                     # slot matched to player ("tank")
    ro = {s: np.linalg.lstsq(np.hstack([Za[:, s], np.ones((len(Za), 1))]), Pa[:, s2e[s]], rcond=None)[0] for s in s2e}
    dec = lambda c, z: np.concatenate([z, [1.0]]) @ c

    e_true, e_noop, e_cv = [], [], []
    for i, (f, tanks, head, a, sh) in enumerate(load_episodes(n_eps, base, decorrelate=True)):
        if len(f) < STACK + 4:
            continue
        Z, idx, sp = _bind_ep(m, seed, dev, f, a)
        if mode == "belief":
            rt = compute_belief(sp, _render2x(base + i, a), a)         # belief on this episode's own 2× render
        else:
            rt = np.zeros((len(a) + 1, NUM_SLOTS), np.float32); rt[:, 0] = 1.0   # hard one-hot @slot0
        for j in range(1, len(Z) - 1):
            ti = idx[j]; act = int(a[min(ti, len(a) - 1)])
            r = torch.from_numpy(rt[min(ti, len(rt) - 1)]).float()[None].to(dev)
            win = torch.from_numpy(np.stack([Z[j - 1], Z[j]])).float()[None].to(dev)
            zt = Z[j] + m.predictor(win, torch.tensor([act]).to(dev), route=r)[0].cpu().numpy()
            zn = Z[j] + m.predictor(win, torch.tensor([NOOP]).to(dev), route=r)[0].cpu().numpy()
            te = tanks[min(ti + 1, len(tanks) - 1), s2e[pslot], :2]
            e_true.append(np.hypot(*(dec(ro[pslot], zt[pslot])[:2] - te)))
            e_noop.append(np.hypot(*(dec(ro[pslot], zn[pslot])[:2] - te)))
            cur = dec(ro[pslot], Z[j][pslot])[:2]; prev = dec(ro[pslot], Z[j - 1][pslot])[:2]
            e_cv.append(np.hypot(*((cur + (cur - prev)) - te)))
    return float(np.median(e_true)), float(np.median(e_noop)), float(np.median(e_cv))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--train", action="store_true"); ap.add_argument("--gate", action="store_true")
    ap.add_argument("--steps", type=int, default=2000); args = ap.parse_args()
    if args.train:
        train(steps=args.steps)
    if args.gate:
        FUSED_HARD = os.path.join(HERE, "entity_jepa_combat_fused.pt")   # build-1: fused seed + HARD routing
        for nm, ck, md in [("BASELINE fused+hard", FUSED_HARD, "hard"),
                           ("REDUNDANCY fused+belief", CKPT, "belief")]:
            t, n, c = agency_use_gate(ck, mode=md)
            print(f"{nm}: player 1-step err TRUE {t:.2f}px | NOOP {n:.2f}px | CV {c:.2f}px  "
                  f"-> uses-action {'YES' if t < n - 0.2 else 'no'}")
