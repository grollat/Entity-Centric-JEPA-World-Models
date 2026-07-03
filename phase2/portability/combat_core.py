"""
Combat CORE (binder + predictor only — NOT the conditioning/recipe modules), trained on the existing C2 seed,
then the DECORRELATED SEPARATION GATE — the decisive cheap test of whether the ~11px seed is good enough to
BIND the two tanks before committing to a full recipe train.

n_dynamic=2 (the 2 tanks; shells deferred), num_slots=4, num_actions=6, seed = SeedCandidates(C2) on the
combat Transporter. The gate evaluates on DECORRELATED play (independent enemy) and reports the full slot×tank
R² matrix + specialization gap (diag − best off-diag), identity-swap rate, and seed error ABSOLUTE and
RELATIVE-to-entity (tank extent) / relative-to-conv-patch (~8px) — the cross-game size-relative budget.

    python -m portability.combat_core --train --steps 2000
    python -m portability.combat_core --gate
"""
from __future__ import annotations
import os, sys, time, json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from jepa.models import (EntityJEPA, covariance_loss, motion_weighted_recon_loss, rate_loss,
                         variance_loss_per_slot)
from jepa.train import get_device
from portability.seed_candidates import SeedCandidates
from portability.combat_episodes import load_episodes, TANKS
from portability.separation_gate import _r2, GAP_THRESH

N_DYNAMIC, NUM_SLOTS, NUM_ACTIONS = 2, 4, 6
STACK, STRIDE, NSTEPS = 4, 3, 5
W, H = 200.0, 240.0
TANK_EXTENT, PATCH = 12.0, 8.0          # hull bbox; conv1 receptive read ~8px
HERE = os.path.dirname(os.path.abspath(__file__))
TRANSP = os.path.join(HERE, "transporter_combat.pt")
CKPT = os.path.join(HERE, "entity_jepa_combat.pt")
OUTNPZ = os.path.join(os.path.dirname(HERE), "results", "combat_gbind.npz")


def _seed(dev):
    return SeedCandidates(dev, TRANSP, num_actions=NUM_ACTIONS)   # C2 default; 6 actions


class CombatDataset(Dataset):
    def __init__(self, dev, n_eps=50, base=0):
        seed = _seed(dev); self.frames, self.sp, self.acts, self.index = [], [], [], []
        for f, tanks, head, a, sh in load_episodes(n_eps, base):
            if len(f) < STACK + NSTEPS * STRIDE + 2:
                continue
            fr = f.astype(np.float32) / 255.0
            sp = seed.seed_positions(fr, a, N_DYNAMIC)            # (T,2,2) pixels-only, C2
            ep = len(self.frames); self.frames.append(f); self.sp.append(sp); self.acts.append(a)
            for t in range(STACK, len(f) - 1 - NSTEPS * STRIDE):
                self.index.append((ep, t))

    def __len__(self):
        return len(self.index)

    def _stack(self, ep, end):
        f = self.frames[ep]; idx = [max(0, end - (STACK - 1 - k) * STRIDE) for k in range(STACK)]
        return f[idx].astype(np.float32) / 255.0

    def __getitem__(self, i):
        ep, t = self.index[i]; s, L = STRIDE, NSTEPS
        obs = np.stack([self._stack(ep, t + j * s) for j in range(L + 1)])
        pos = np.stack([self.sp[ep][t + j * s] for j in range(L + 1)])
        a = self.acts[ep]; act = np.array([a[min(t + j * s, len(a) - 1)] for j in range(L)], np.int64)
        phi = np.stack([np.linalg.norm(self.sp[ep][t + (j + 1) * s] - self.sp[ep][t + j * s], axis=-1) for j in range(L)], 0)
        return (torch.from_numpy(obs).float(), torch.from_numpy(pos).float(),
                torch.from_numpy(act), torch.from_numpy(phi).float())


def _per_slot_rate(z, phi, slot, L):
    s = torch.cat([(z[t + 1][:, slot] - z[t][:, slot]).norm(dim=1) for t in range(L)])
    p = torch.cat([phi[:, t, slot] for t in range(L)]); return rate_loss(s, p)


def _step(m, opt, obs, pos, act, phi, lk):
    Lp1 = obs.shape[1]; L = Lp1 - 1
    z = [m.bind_cond(obs[:, i], pos[:, i]) for i in range(Lp1)]; d = z[0].shape[-1]
    sig = (torch.stack(z, 1).detach()[:, 1:] - torch.stack(z, 1).detach()[:, :-1]).reshape(-1, *z[0].shape[1:]).std(0).clamp_min(1e-3)
    align = obs.new_zeros(()); incr = obs.new_zeros(()); win = [z[0], z[1]]
    for i in range(2, Lp1):
        out = m.predictor(torch.stack(win, 1), act[:, i - 1], effector_slot=0)   # action → discovered effector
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


def _model(dev):
    return EntityJEPA(num_slots=NUM_SLOTS, d_slot=32, num_actions=NUM_ACTIONS, in_frames=STACK, use_decoder=True,
                      pred_window=2, conditional=True, n_dynamic=N_DYNAMIC, motion_content=True).to(dev)


def _model_head(dev):
    """build-7: same model + the direct orientation-increment head (ori_head=True). All other params identical to
    _model, so the relational predictor / binder train exactly as before; the head adds the action→Δo pathway."""
    return EntityJEPA(num_slots=NUM_SLOTS, d_slot=32, num_actions=NUM_ACTIONS, in_frames=STACK, use_decoder=True,
                      pred_window=2, conditional=True, n_dynamic=N_DYNAMIC, motion_content=True, ori_head=True).to(dev)


def _model_subchan(dev):
    """build-9: head owns a dedicated orientation SUB-CHANNEL (last 2 slot dims). ori_head (the Δo predictor) +
    ori_subchannel (orientation lives in/read from the reserved dims; predictor reads-but-doesn't-write them)."""
    return EntityJEPA(num_slots=NUM_SLOTS, d_slot=32, num_actions=NUM_ACTIONS, in_frames=STACK, use_decoder=True,
                      pred_window=2, conditional=True, n_dynamic=N_DYNAMIC, motion_content=True,
                      ori_head=True, ori_subchannel=True).to(dev)


def _model_general(dev):
    """build-8: NO special head — orientation stays in the slot (relational); the predictor bakes in a CV baseline
    and predicts the deviation (cv_baseline=True). Tests whether the relational predictor ALONE matches build-7's
    head at onset, capturing self- AND world-caused rotation in one general mechanism."""
    return EntityJEPA(num_slots=NUM_SLOTS, d_slot=32, num_actions=NUM_ACTIONS, in_frames=STACK, use_decoder=True,
                      pred_window=2, conditional=True, n_dynamic=N_DYNAMIC, motion_content=True, cv_baseline=True).to(dev)


def train(steps=2000):
    dev = get_device(); ds = CombatDataset(dev, n_eps=50)
    print(f"combat core: {len(ds)} windows over {len(ds.frames)} eps; n_dynamic={N_DYNAMIC} slots={NUM_SLOTS}", flush=True)
    dl = DataLoader(ds, batch_size=32, shuffle=True, drop_last=True); m = _model(dev)
    opt = torch.optim.Adam(m.parameters(), lr=3e-4)
    lk = dict(lam_inv=25., lam_recon=50., lam_var=25., lam_cov=1., lam_rate=25., lam_incr=25., gamma=1., motion_weight=500.)
    m.train(); it = 0; t0 = time.time()
    while it < steps:
        for o, p, a, ph in dl:
            log = _step(m, opt, o.to(dev), p.to(dev), a.to(dev), ph.to(dev), lk)
            if it % 250 == 0:
                print(f"  step {it} loss {log['loss']:.2f} align {log['align']:.2f} ss {np.round(log['ss'],3).tolist()} ({time.time()-t0:.0f}s)", flush=True)
            it += 1
            if it >= steps:
                break
    torch.save({"model": m.state_dict()}, CKPT); print(f"saved {CKPT}", flush=True)


@torch.no_grad()
def gate(n_eps=14, base=900):
    dev = get_device(); m = _model(dev); m.load_state_dict(torch.load(CKPT, map_location=dev)["model"]); m.eval()
    seed = _seed(dev)
    Z, TR, swaps, nfr = [], [], 0, 0
    pxs, exs = [], []                                   # for decorrelation sanity
    for f, tanks, head, a, sh in load_episodes(n_eps, base, decorrelate=True):   # INDEPENDENT enemy
        if len(f) < STACK + 3:
            continue
        fr = f.astype(np.float32) / 255.0; sp = seed.seed_positions(fr, a, N_DYNAMIC)
        assign_prev = None
        for t in range(STACK, len(f) - 1):
            stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            Z.append(m.bind_cond(torch.from_numpy(stk).float()[None].to(dev),
                     torch.from_numpy(sp[t].astype(np.float32))[None].to(dev))[0].cpu().numpy())
            TR.append(tanks[t]); pxs.append(tanks[t, 0]); exs.append(tanks[t, 1])
            # identity swap: nearest seed-slot → tank assignment, flips vs previous frame?
            tn = np.stack([tanks[t, :, 0] / W * 2 - 1, tanks[t, :, 1] / H * 2 - 1], -1)
            d = np.array([[np.linalg.norm(sp[t, s] - tn[e]) for e in range(2)] for s in range(2)])
            assign = 0 if d[0, 0] + d[1, 1] <= d[0, 1] + d[1, 0] else 1
            if assign_prev is not None and assign != assign_prev:
                swaps += 1
            assign_prev = assign; nfr += 1
    Z = np.array(Z); TR = np.array(TR)
    tn = np.stack([TR[:, :, 0] / W * 2 - 1, TR[:, :, 1] / H * 2 - 1], -1)
    R = np.array([[_r2(Z[:, s], tn[:, e]) for e in range(2)] for s in range(N_DYNAMIC)])
    pxs, exs = np.array(pxs), np.array(exs)
    corr = max(abs(np.corrcoef(pxs[:, 1], exs[:, 1])[0, 1]), abs(np.corrcoef(pxs[:, 0], exs[:, 0])[0, 1]))
    from scipy.optimize import linear_sum_assignment
    ri, ci = linear_sum_assignment(-R); s2e = {int(s): int(e) for s, e in zip(ri, ci)}
    print("=" * 76); print(f"COMBAT G-bind — DECORRELATED separation gate ({len(Z)} frames; enemy↔player corr {corr:.2f})")
    print(f"  {'slot→tank':<14}" + "".join(f"{n:>12}" for n in TANKS))
    for s in range(N_DYNAMIC):
        print(f"  slot{s}→{TANKS[s2e[s]]:<8}" + "".join(f"{R[s, e]:>12.3f}" for e in range(2)))
    res = {}
    for s, e in s2e.items():
        gap = R[s, e] - R[s, 1 - e]; res[TANKS[e]] = dict(diag=float(R[s, e]), gap=float(gap),
                                                          verdict="SEPARATED" if gap >= GAP_THRESH else "ENTANGLED")
        print(f"  {TANKS[e]:>9}: diag {R[s, e]:.3f}  gap {gap:+.3f}  -> {res[TANKS[e]]['verdict']}")
    swap_rate = swaps / max(1, nfr)
    print(f"  identity-swap rate (decorrelated): {swap_rate:.1%}")
    # seed error absolute + size-relative
    serr = {}
    for ti, n in enumerate(TANKS):
        sp_err = []
        for f, tanks, head, a, sh in load_episodes(6, base + 50, decorrelate=True):
            fr = f.astype(np.float32) / 255.0; sp = seed.seed_positions(fr, a, N_DYNAMIC)
            # match slot to this tank per episode by mean nearest
            costs = [np.median(np.hypot((sp[:, s, 0] + 1) / 2 * W - tanks[:, ti, 0], (sp[:, s, 1] + 1) / 2 * H - tanks[:, ti, 1])) for s in range(N_DYNAMIC)]
            sp_err.append(min(costs))
        e = float(np.median(sp_err)); serr[n] = e
        print(f"  {n:>9} seed err {e:4.1f}px = {e/TANK_EXTENT:.2f}×tank-extent = {e/PATCH:.2f}×conv-patch")
    worst = min(v["gap"] for v in res.values())
    verdict = "PASS (seed binds tanks cleanly → proceed to recipe)" if worst >= GAP_THRESH else "FAIL (seed-limited → tighten game-agnostically)"
    print(f"  GATE: {verdict}"); print("=" * 76)
    np.savez(OUTNPZ, R=R, sep=json.dumps(res), swap_rate=swap_rate, corr=corr,
             seed_err=json.dumps(serr), tank_extent=TANK_EXTENT, patch=PATCH)
    print(f"saved {OUTNPZ}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--train", action="store_true"); ap.add_argument("--gate", action="store_true")
    ap.add_argument("--steps", type=int, default=2000); a = ap.parse_args()
    if a.train:
        train(a.steps)
    if a.gate:
        gate()
