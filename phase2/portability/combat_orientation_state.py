"""
Combat build-4 — orientation in the slot STATE (pose-aware world model). Build-3 found agency-use is starved
for a REPRESENTATIONAL reason: the slot carries position, but the action barely moves position (rotate-in-place
≈0; translation 2px/f, noisy). The action DOES move orientation strongly (build-2: action→Δθ +0.55). Fix on the
state side: read a per-frame ORIENTATION TENSOR o=[m20−m02, 2·m11] (∝[cos2θ,sin2θ]·anisotropy — wrap-free,
magnitude=confidence) from a 2× foveated, motion-masked patch at each seeded position, and inject it into the
slot (models.py `bind_cond(ori=)`). Then the predictor's w=2 window exposes Δθ for free; action stays
soft-belief-routed (NOT broadcast). Decisive gate (readout-free): does the effector slot's predicted Δθ under
true-action beat NOOP — i.e. did orientation give the action something strong to drive?

    python -m portability.combat_orientation_state --train --gate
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
from sim import NOOP
import portability.combat_core as cc
from portability.combat_core import (CombatDataset, _model, _per_slot_rate, STACK, STRIDE, NSTEPS,
                                     NUM_SLOTS, N_DYNAMIC, W, H)
from portability.combat_episodes import load_episodes
import portability.combat_redundancy as red                      # importing patches cc._seed -> fused seed
from portability.combat_redundancy import compute_belief, _render2x, RES
from portability.combat_foveation_sweep import _mask_bbox
from portability.separation_gate import _r2

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "entity_jepa_combat_pose.pt")
TANK = 12.0


def _sim(sp_s):                                                  # (T,2) [-1,1] -> sim coords
    return np.stack([(sp_s[:, 0] + 1) / 2 * W, (sp_s[:, 1] + 1) / 2 * H], 1)


def ori_tensor(f2, pos_sim, sW=RES, sH=RES):
    """o=[m20−m02, 2·m11]/(m20+m02) per frame at the seeded position: motion-masked foveated moment tensor,
    anisotropy-normalized (∈[-1,1], magnitude=eccentricity=confidence). Generic anisotropic-object read."""
    R = 1.6 * TANK / W * sW; out = np.zeros((len(f2), 2), np.float32)
    for t in range(1, len(f2)):
        cx, cy = pos_sim[t, 0] / W * sW, pos_sim[t, 1] / H * sH
        bb = _mask_bbox(f2, t, cx, cy, R)
        if bb is None:
            continue
        ccx, ccy, Rb = bb; Hh, Ww = f2[t].shape
        x0, x1 = max(0, int(ccx - Rb)), min(Ww, int(ccx + Rb) + 1)
        y0, y1 = max(0, int(ccy - Rb)), min(Hh, int(ccy + Rb) + 1)
        sub = f2[t][y0:y1, x0:x1].astype(np.float64)
        if sub.sum() < 1e-6 or sub.shape[0] < 3 or sub.shape[1] < 3:
            continue
        ys, xs = np.mgrid[y0:y1, x0:x1]; w = sub / sub.sum()
        mx = (w * xs).sum(); my = (w * ys).sum()
        m20 = (w * (xs - mx) ** 2).sum(); m02 = (w * (ys - my) ** 2).sum(); m11 = (w * (xs - mx) * (ys - my)).sum()
        tr = m20 + m02 + 1e-6
        out[t] = [(m20 - m02) / tr, 2 * m11 / tr]
    return out


class OriDataset(CombatDataset):
    def __init__(self, dev, n_eps=50, base=0):
        super().__init__(dev, n_eps, base)                       # cc._seed patched to fused by combat_redundancy
        self.route, self.ori = [], []
        for ep in range(len(self.frames)):
            f2 = _render2x(base + ep, self.acts[ep])
            self.route.append(compute_belief(self.sp[ep], f2, self.acts[ep]))
            o = np.stack([ori_tensor(f2, _sim(self.sp[ep][:, s])) for s in range(N_DYNAMIC)], 1)  # (T,2,2)
            self.ori.append(o.astype(np.float32))
        av = np.mean([np.linalg.norm(o.reshape(-1, 2), axis=1).mean() for o in self.ori])
        print(f"pose dataset: {len(self.frames)} eps | mean |o| {av:.3f} (anisotropy/confidence)", flush=True)

    def __getitem__(self, i):
        obs, pos, act, phi = super().__getitem__(i)
        ep, t = self.index[i]; s, L = STRIDE, NSTEPS
        idxs = [min(t + j * s, len(self.route[ep]) - 1) for j in range(L + 1)]
        route = np.stack([self.route[ep][k] for k in idxs]); ori = np.stack([self.ori[ep][k] for k in idxs])
        return obs, pos, act, phi, torch.from_numpy(route).float(), torch.from_numpy(ori).float()


def _step_ori(m, opt, obs, pos, act, phi, route, ori, lk):
    Lp1 = obs.shape[1]; L = Lp1 - 1
    z = [m.bind_cond(obs[:, i], pos[:, i], ori=ori[:, i]) for i in range(Lp1)]; d = z[0].shape[-1]
    sig = (torch.stack(z, 1).detach()[:, 1:] - torch.stack(z, 1).detach()[:, :-1]).reshape(-1, *z[0].shape[1:]).std(0).clamp_min(1e-3)
    align = obs.new_zeros(()); incr = obs.new_zeros(()); win = [z[0], z[1]]
    for i in range(2, Lp1):
        out = m.predictor(torch.stack(win, 1), act[:, i - 1], route=route[:, i - 1])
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


def train(steps=1800):
    dev = get_device(); ds = OriDataset(dev, n_eps=50)
    print(f"combat pose: {len(ds)} windows; orientation-in-state + belief-routed action", flush=True)
    dl = DataLoader(ds, batch_size=32, shuffle=True, drop_last=True); m = _model(dev)
    opt = torch.optim.Adam(m.parameters(), lr=3e-4)
    lk = dict(lam_inv=25., lam_recon=50., lam_var=25., lam_cov=1., lam_rate=25., lam_incr=25., gamma=1., motion_weight=500.)
    m.train(); it = 0; t0 = time.time()
    while it < steps:
        for o, p, a, ph, rt, ori in dl:
            log = _step_ori(m, opt, o.to(dev), p.to(dev), a.to(dev), ph.to(dev), rt.to(dev), ori.to(dev), lk)
            if it % 250 == 0:
                print(f"  step {it} loss {log['loss']:.2f} align {log['align']:.2f} ss {np.round(log['ss'],3).tolist()} ({time.time()-t0:.0f}s)", flush=True)
            it += 1
            if it >= steps:
                break
    torch.save({"model": m.state_dict()}, CKPT); print(f"saved {CKPT}", flush=True)


# ---------------------------------------------------------------- DECISIVE GATE: does the action drive Δθ?
@torch.no_grad()
def _bind_ori(m, seed, dev, f, f2, a):
    fr = f.astype(np.float32) / 255.0; sp = seed.seed_positions(fr, a, N_DYNAMIC)
    ori = np.stack([ori_tensor(f2, _sim(sp[:, s])) for s in range(N_DYNAMIC)], 1)        # (T,2,2)
    Z, O, idx = [], [], []
    for t in range(STACK, len(f) - 1):
        stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
        oin = torch.from_numpy(ori[t]).float()[None].to(dev)
        Z.append(m.bind_cond(torch.from_numpy(stk).float()[None].to(dev),
                             torch.from_numpy(sp[t]).float()[None].to(dev), ori=oin)[0].cpu().numpy())
        O.append(ori[t]); idx.append(t)
    return np.array(Z), np.array(O), np.array(idx), sp


@torch.no_grad()
def gate(n_eps=18, base=4100):
    dev = get_device(); m = _model(dev); m.load_state_dict(torch.load(CKPT, map_location=dev)["model"]); m.eval()
    seed = cc._seed(dev)
    # orientation readout (slot -> o tensor); o is high-variance so this is well-conditioned (unlike pos)
    Za, Oa = [], []
    for i, (f, tanks, head, a, sh) in enumerate(load_episodes(8, base - 100, decorrelate=True)):
        if len(f) < STACK + 3:
            continue
        Z, O, idx, sp = _bind_ori(m, seed, dev, f, _render2x(base - 100 + i, a), a); Za.append(Z); Oa.append(O)
    Za = np.concatenate(Za); Oa = np.concatenate(Oa)
    oro = {s: np.linalg.lstsq(np.hstack([Za[:, s], np.ones((len(Za), 1))]), Oa[:, s], rcond=None)[0] for s in range(N_DYNAMIC)}
    odec = lambda c, z: np.concatenate([z, [1.0]]) @ c
    var_now = float(Za[:, 0].std(0).mean())

    e_true, e_noop, e_cv, raw_true, raw_noop = [], [], [], [], []
    for i, (f, tanks, head, a, sh) in enumerate(load_episodes(n_eps, base, decorrelate=True)):
        if len(f) < STACK + 4:
            continue
        Z, O, idx, sp = _bind_ori(m, seed, dev, f, _render2x(base + i, a), a)
        rt = compute_belief(sp, _render2x(base + i, a), a)
        sig = np.std(np.diff(Z, axis=0).reshape(-1, Z.shape[-1]), 0) + 1e-3
        for j in range(1, len(Z) - 1):
            ti = idx[j]; ps = int(np.argmax(rt[min(ti, len(rt) - 1)]))             # believed-player slot
            r = torch.from_numpy(rt[min(ti, len(rt) - 1)]).float()[None].to(dev)
            win = torch.from_numpy(np.stack([Z[j - 1], Z[j]])).float()[None].to(dev)
            zt = Z[j] + m.predictor(win, torch.tensor([int(a[min(ti, len(a) - 1)])]).to(dev), route=r)[0].cpu().numpy()
            zn = Z[j] + m.predictor(win, torch.tensor([NOOP]).to(dev), route=r)[0].cpu().numpy()
            o_true_next = O[j + 1, ps]
            e_true.append(np.linalg.norm(odec(oro[ps], zt[ps]) - o_true_next))
            e_noop.append(np.linalg.norm(odec(oro[ps], zn[ps]) - o_true_next))
            e_cv.append(np.linalg.norm(odec(oro[ps], Z[j][ps] + (Z[j][ps] - Z[j - 1][ps])) - o_true_next))
            raw_true.append(np.linalg.norm((zt[ps] - Z[j + 1][ps]) / sig)); raw_noop.append(np.linalg.norm((zn[ps] - Z[j + 1][ps]) / sig))
    res = dict(o_true=float(np.median(e_true)), o_noop=float(np.median(e_noop)), o_cv=float(np.median(e_cv)),
               raw_true=float(np.median(raw_true)), raw_noop=float(np.median(raw_noop)), slot_var=var_now)
    uses = res["o_true"] < res["o_noop"] - 0.02 and res["o_true"] < res["o_cv"]
    L = ["=" * 92, "COMBAT BUILD-4 — pose-aware: DECISIVE gate (does the action drive Δθ in the slot state?)", "-" * 92,
         f"  orientation-prediction err (player slot, slot-space o-readout): TRUE {res['o_true']:.3f} | "
         f"NOOP {res['o_noop']:.3f} | CV {res['o_cv']:.3f}",
         f"  raw slot-space pred err: TRUE {res['raw_true']:.2f} | NOOP {res['raw_noop']:.2f} "
         f"(build-3 position-only gap was ~30%)",
         f"  slot batch-variance now {res['slot_var']:.4f} (build-3 was 0.001–0.006; readout needs ~0.05)",
         "-" * 92,
         f"  VERDICT: {'PASS — orientation gave the action a strong target; model USES agency → proceed to rollout/dynamics gates' if uses else 'FAIL — action still does not drive Δθ in-model → deeper representational/learning problem (off-ramp)'}",
         "=" * 92]
    print("\n".join(L))
    rd = os.path.join(os.path.dirname(HERE), "results"); os.makedirs(rd, exist_ok=True)
    np.savez(os.path.join(rd, "combat_orientation_state.npz"), report="\n".join(L), **res)
    print("saved results/combat_orientation_state.npz")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--train", action="store_true"); ap.add_argument("--gate", action="store_true")
    ap.add_argument("--steps", type=int, default=1800); args = ap.parse_args()
    if args.train:
        train(steps=args.steps)
    if args.gate:
        gate()
