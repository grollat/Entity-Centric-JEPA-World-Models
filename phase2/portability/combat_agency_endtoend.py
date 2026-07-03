"""
Combat build-6 — close agency END-TO-END (drop the oracle). Build-5 proved agency is learnable on the clean
proto-object read (per-step action→Δθ +0.90 on fixed geometry) and an ORACLE-routed retrain made the predictor
use the action. Build-6 re-gates WITHOUT the oracle, using a real belief P(slot=player) recomputed on the clean
read — which should be far sharper than build-3's 66% because the window bug (that corrupted Δθ) is fixed and the
belief reads action↔Δθ. Coupling: fixing the read should sharpen the belief for free.

    python -m portability.combat_agency_endtoend --coupling   # belief accuracy on the clean read
    python -m portability.combat_agency_endtoend --train --gate
"""
from __future__ import annotations
import os, sys, json, time
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from sim import LEFT, RIGHT, UP, DOWN, NOOP
import portability.combat_episodes as ce
import portability.combat_orientation_state as cos                  # _model, _step_ori, _sim, cc(fused seed)
from portability.combat_redundancy import _render2x, RES
from portability.combat_agency_floor import proto_mask, _moments_mask
from portability.combat_core import STACK, STRIDE, NSTEPS, NUM_SLOTS, N_DYNAMIC, W, H

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "entity_jepa_combat_e2e.pt")
N_BELIEF = 15; TEMP = 0.2
# Orientation NORMALIZATION (build-6b): represent θ as the UNIT direction [cos2θ,sin2θ] scaled by NORM_A, NOT the
# anisotropy-weighted tensor. (1) drops the magnitude noise — |o|(anisotropy) wobbles frame-to-frame even with no
# turn, contaminating Δo so the predictor can't isolate rotation → predicts ~constant (CV). (2) scale-matched to
# position: a full 360° heading sweep traces the 2θ circle twice (arc 4π); position full range is 2 ([-1,1]) →
# NORM_A = 2/(4π) = 1/(2π), so a given %-of-360° rotation = the same %-of-game-dimension translation in feature Δ.
NORM_A = 1.0 / (2.0 * np.pi)
ANISO_FLOOR = 0.05            # below this the read is too isotropic to trust a direction → emit 0 (no-orientation)


def proto_read_slot(g2, pos_sim):
    """clean proto-object read per frame: moments θ (mod π, flip-free) + NORMALIZED orientation feature
    o = NORM_A·[cos2θ,sin2θ] (unit direction, magnitude-noise removed, position-scale-matched)."""
    T = len(g2); th = np.full(T, np.nan); o = np.zeros((T, 2))
    for t in range(T):
        m = proto_mask(g2[t], pos_sim[t, 0] / W * RES, pos_sim[t, 1] / H * RES)
        if m is None:
            continue
        mo = _moments_mask(g2[t], m)
        if mo is not None and mo[1] > ANISO_FLOOR:                  # mo[1] = anisotropy (confidence)
            th[t] = mo[0]; o[t] = [NORM_A * np.cos(2 * mo[0]), NORM_A * np.sin(2 * mo[0])]
    return th, o


def belief_and_ori(sp, g2, acts, N=N_BELIEF, temp=TEMP):
    """P(slot=player) from action↔(translation, clean Δθ) + the per-slot orientation tensor for the state.
    Returns route (T,NUM_SLOTS) soft, ori (T,N_DYNAMIC,2), P (T,N_DYNAMIC)."""
    sgn = np.array([{LEFT: -1, RIGHT: 1}.get(int(a), 0) for a in acts], float)
    trans = np.array([1.0 if int(a) in (UP, DOWN) else 0.0 for a in acts]); T = len(acts)
    score = np.zeros((T, N_DYNAMIC)); oris = []
    for s in range(N_DYNAMIC):
        th, o = proto_read_slot(g2, cos._sim(sp[:, s])); oris.append(o)
        dth = np.concatenate([[np.nan], (np.diff(th) + np.pi / 2) % np.pi - np.pi / 2])     # flip-free Δθ
        disp = np.concatenate([[0], np.linalg.norm(np.diff(sp[:, s], axis=0), axis=1)])
        for t in range(T):
            lo = max(0, t - N); rc = tc = 0.0
            d, a = dth[lo:t + 1], sgn[lo:t + 1]; mk = ~np.isnan(d)
            if mk.sum() > 5 and np.std(a[mk]) > 1e-6 and np.std(d[mk]) > 1e-6:
                rc = np.corrcoef(d[mk], a[mk])[0, 1]
            dd, tp = disp[lo:t + 1], trans[lo:t + 1]
            if len(dd) > 5 and np.std(dd) > 1e-6 and np.std(tp) > 1e-6:
                tc = np.corrcoef(dd, tp)[0, 1]
            score[t, s] = np.nan_to_num(rc) + np.nan_to_num(tc)
    e = np.exp((score - score.max(1, keepdims=True)) / temp); P = e / e.sum(1, keepdims=True)
    route = np.zeros((T, NUM_SLOTS), np.float32); route[:, :N_DYNAMIC] = P
    return route, np.stack(oris, 1).astype(np.float32), P


def _player_slot(sp, tanks):
    tn = np.stack([tanks[:, :, 0] / W * 2 - 1, tanks[:, :, 1] / H * 2 - 1], -1)
    return np.array([int(np.argmin([np.linalg.norm(sp[t, s] - tn[t, 0]) for s in range(N_DYNAMIC)])) for t in range(len(sp))])


def coupling_check(n_eps=14, base=4200):
    """does the belief sharpen on the clean read? accuracy of argmax P(slot=player) vs the true player slot."""
    dev = cos.get_device(); seed = cos.cc._seed(dev)
    hits = n = 0; maxP = []
    for ep, (f, tanks, head, a, sh) in enumerate(ce.load_episodes(n_eps, base, decorrelate=True, turn_rich=True)):
        if len(f) < 16:
            continue
        sp = seed.seed_positions(f.astype(np.float32) / 255.0, a, N_DYNAMIC); g2 = _render2x(base + ep, a)
        _, _, P = belief_and_ori(sp, g2, a); ps = _player_slot(sp, tanks)
        hits += int((np.argmax(P, 1) == ps).sum()); n += len(P); maxP += list(P.max(1))
    acc = hits / max(1, n)
    L = ["=" * 90, "BUILD-6 COUPLING CHECK — belief P(slot=player) on the CLEAN proto-object read", "-" * 90,
         f"  belief accuracy (argmax = true player slot): {acc:.0%}   (build-3 on the broken read: 66%)",
         f"  mean confidence max-P: {np.mean(maxP):.2f}   (build-3: 0.66)",
         f"  ⇒ {'belief SHARPENED — proceed to no-oracle retrain' if acc > 0.66 else 'belief not sharper — needs longer window / lower temp'}",
         "=" * 90]
    print("\n".join(L))
    rd = os.path.join(os.path.dirname(HERE), "results"); os.makedirs(rd, exist_ok=True)
    np.savez(os.path.join(rd, "combat_agency_endtoend_coupling.npz"), acc=acc, maxP=float(np.mean(maxP)), report="\n".join(L))
    print("saved results/combat_agency_endtoend_coupling.npz")
    return acc


class E2EDataset(Dataset):
    """proto-object orientation in the state + SOFT BELIEF routing (no oracle)."""
    def __init__(self, base=0, n_eps=46):
        dev = cos.get_device(); seed = cos.cc._seed(dev)
        self.frames, self.sp, self.acts, self.route, self.ori, self.index = [], [], [], [], [], []
        for ep, (f, tanks, head, a, sh) in enumerate(ce.load_episodes(n_eps, base, decorrelate=True, turn_rich=True)):
            if len(f) < STACK + NSTEPS * STRIDE + 2:
                continue
            sp = seed.seed_positions(f.astype(np.float32) / 255.0, a, N_DYNAMIC); g2 = _render2x(base + ep, a)
            route, ori, _ = belief_and_ori(sp, g2, a)
            i0 = len(self.frames); self.frames.append(f); self.sp.append(sp); self.acts.append(a)
            self.route.append(route); self.ori.append(ori)
            for t in range(STACK, len(f) - 1 - NSTEPS * STRIDE):
                self.index.append((i0, t))

    def __len__(self):
        return len(self.index)

    def _st(self, ep, end):
        ff = self.frames[ep]; idx = [max(0, end - (STACK - 1 - k) * STRIDE) for k in range(STACK)]
        return ff[idx].astype(np.float32) / 255.0

    def __getitem__(self, i):
        ep, t = self.index[i]
        obs = np.stack([self._st(ep, t + j * STRIDE) for j in range(NSTEPS + 1)])
        pos = np.stack([self.sp[ep][t + j * STRIDE] for j in range(NSTEPS + 1)])
        a = self.acts[ep]; act = np.array([a[min(t + j * STRIDE, len(a) - 1)] for j in range(NSTEPS)], np.int64)
        phi = np.stack([np.linalg.norm(self.sp[ep][t + (j + 1) * STRIDE] - self.sp[ep][t + j * STRIDE], axis=-1) for j in range(NSTEPS)], 0)
        rt = np.stack([self.route[ep][min(t + j * STRIDE, len(self.route[ep]) - 1)] for j in range(NSTEPS + 1)])
        ori = np.stack([self.ori[ep][min(t + j * STRIDE, len(self.ori[ep]) - 1)] for j in range(NSTEPS + 1)])
        return (torch.from_numpy(obs).float(), torch.from_numpy(pos).float(), torch.from_numpy(act),
                torch.from_numpy(phi).float(), torch.from_numpy(rt).float(), torch.from_numpy(ori).float())


def _step_onset(m, opt, obs, pos, act, phi, route, ori, lk, beta):
    """like cos._step_ori but the PREDICTION loss (align+incr) is weighted per step by orientation ACCELERATION
    (computed from the PIXEL ori, never the oracle): w = 1 + β·‖Δo[i]−Δo[i-1]‖, high exactly where extrapolation
    fails (turn onset/end) so the action becomes NECESSARY and the predictor must learn action→Δθ there."""
    Lp1 = obs.shape[1]; L = Lp1 - 1
    z = [m.bind_cond(obs[:, i], pos[:, i], ori=ori[:, i]) for i in range(Lp1)]; d = z[0].shape[-1]
    sig = (torch.stack(z, 1).detach()[:, 1:] - torch.stack(z, 1).detach()[:, :-1]).reshape(-1, *z[0].shape[1:]).std(0).clamp_min(1e-3)
    align = obs.new_zeros(()); incr = obs.new_zeros(()); wsum = obs.new_zeros(()); win = [z[0], z[1]]
    for i in range(2, Lp1):
        out = m.predictor(torch.stack(win, 1), act[:, i - 1], route=route[:, i - 1]); zhat = win[-1] + out
        a_i = (((zhat - z[i].detach()) / sig) ** 2).mean(dim=(1, 2))                      # (B,)
        c_i = (((out - (z[i].detach() - z[i - 1].detach())) / sig) ** 2).mean(dim=(1, 2))  # (B,)
        accel = ((ori[:, i] - ori[:, i - 1]) - (ori[:, i - 1] - ori[:, i - 2])).norm(dim=-1).sum(-1)  # (B,) PIXEL ori
        w = (1.0 + beta * accel).clamp(max=50.0)                                          # necessity weight (capped)
        align = align + (w * a_i).sum(); incr = incr + (w * c_i).sum(); wsum = wsum + w.sum(); win = [win[1], zhat]
    align = align / wsum.clamp_min(1.0); incr = incr / wsum.clamp_min(1.0)
    recon = cos.motion_weighted_recon_loss(m.decoder(z[0])[0], obs[:, 0], lk["motion_weight"])
    var = cos.variance_loss_per_slot(z[0], lk["gamma"]); cov = cos.covariance_loss(z[0].reshape(-1, d))
    rate = sum(cos._per_slot_rate(z, phi, k, L) for k in range(cos.N_DYNAMIC))
    total = (lk["lam_inv"] * align + lk["lam_recon"] * recon + lk["lam_var"] * var + lk["lam_cov"] * cov
             + lk["lam_rate"] * rate + lk["lam_incr"] * incr)
    opt.zero_grad(); total.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 10.0); opt.step()
    return {"loss": total.item(), "align": align.item(), "ss": z[0].detach().std(0).mean(-1).cpu().numpy()}


def train(steps=1800, beta=50.0):
    dev = cos.get_device(); ds = E2EDataset()
    print(f"e2e dataset: {len(ds)} windows (proto-object ori + SOFT belief routing, no oracle) | onset-β={beta}", flush=True)
    dl = DataLoader(ds, batch_size=32, shuffle=True, drop_last=True); m = cos._model(dev)
    opt = torch.optim.Adam(m.parameters(), lr=3e-4)
    lk = dict(lam_inv=25., lam_recon=50., lam_var=25., lam_cov=1., lam_rate=25., lam_incr=25., gamma=1., motion_weight=500.)
    m.train(); it = 0; t0 = time.time()
    while it < steps:
        for o, p, a, ph, rt, ori in dl:
            args = (m, opt, o.to(dev), p.to(dev), a.to(dev), ph.to(dev), rt.to(dev), ori.to(dev), lk)
            log = _step_onset(*args, beta) if beta > 0 else cos._step_ori(*args)
            if it % 300 == 0:
                print(f"  step {it} loss {log['loss']:.1f} align {log['align']:.2f} ss {np.round(log['ss'],3).tolist()} ({time.time()-t0:.0f}s)", flush=True)
            it += 1
            if it >= steps:
                break
    torch.save({"model": m.state_dict()}, CKPT); print(f"saved {CKPT}", flush=True)


@torch.no_grad()
def gate(ckpt=CKPT, base=6000, n_eps=16):
    """no-oracle gate: orientation-pred true-action vs NOOP, action SOFT-routed by the deployed belief."""
    dev = cos.get_device(); seed = cos.cc._seed(dev)
    m = cos._model(dev); m.load_state_dict(torch.load(ckpt, map_location=dev)["model"]); m.eval()

    def bind_ep(f, a, ep):
        fr = f.astype(np.float32) / 255.0; sp = seed.seed_positions(fr, a, N_DYNAMIC); g2 = _render2x(ep, a)
        route, ori, P = belief_and_ori(sp, g2, a); Z = []
        for t in range(STACK, len(f) - 1):
            stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            Z.append(m.bind_cond(torch.from_numpy(stk).float()[None].to(dev), torch.from_numpy(sp[t]).float()[None].to(dev),
                     ori=torch.from_numpy(ori[t]).float()[None].to(dev))[0].cpu().numpy())
        return np.array(Z), np.array(list(range(STACK, len(f) - 1))), sp, route, ori, P
    # o-readout on calibration
    Za, Oa = [], []
    for ep, (f, tanks, head, a, sh) in enumerate(ce.load_episodes(8, base - 1000, decorrelate=True, turn_rich=True)):
        if len(f) < STACK + 3:
            continue
        Z, idx, sp, route, ori, P = bind_ep(f, a, base - 1000 + ep); ps = _player_slot(sp, tanks)
        for j, t in enumerate(idx):
            Za.append(Z[j, ps[t]]); Oa.append(ori[min(t + 1, len(ori) - 1), ps[t]])
    Za = np.array(Za); Oa = np.array(Oa); oro = np.linalg.lstsq(np.hstack([Za, np.ones((len(Za), 1))]), Oa, rcond=None)[0]
    et, en, ec = [], [], []
    for ep, (f, tanks, head, a, sh) in enumerate(ce.load_episodes(n_eps, base, decorrelate=True, turn_rich=True)):
        if len(f) < STACK + 4:
            continue
        Z, idx, sp, route, ori, P = bind_ep(f, a, base + ep)
        for j in range(1, len(Z) - 1):
            t = idx[j]; ps = int(np.argmax(P[min(t, len(P) - 1)]))               # DEPLOYED belief (no oracle)
            r = torch.from_numpy(route[min(t, len(route) - 1)]).float()[None].to(dev)
            win = torch.from_numpy(np.stack([Z[j - 1], Z[j]])).float()[None].to(dev)
            zt = Z[j] + m.predictor(win, torch.tensor([int(a[min(t, len(a) - 1)])]).to(dev), route=r)[0].cpu().numpy()
            zn = Z[j] + m.predictor(win, torch.tensor([NOOP]).to(dev), route=r)[0].cpu().numpy()
            on = ori[min(t + 1, len(ori) - 1), ps]; dec = lambda z: np.concatenate([z, [1.0]]) @ oro
            et.append(np.linalg.norm(dec(zt[ps]) - on)); en.append(np.linalg.norm(dec(zn[ps]) - on))
            cur = dec(Z[j][ps]); prev = dec(Z[j - 1][ps]); ec.append(np.linalg.norm((cur + (cur - prev)) - on))
    ot, onp, ocv = float(np.median(et)), float(np.median(en)), float(np.median(ec))
    uses = ot < onp - 0.02
    L = ["=" * 90, "BUILD-6 NO-ORACLE GATE — deployed belief routes the action (no oracle, no per-game cue)", "-" * 90,
         f"  orientation-pred err (deployed-belief player slot): TRUE {ot:.3f} | NOOP {onp:.3f} | CV {ocv:.3f}",
         f"  (build-5 ORACLE margin: 0.131 vs 0.225; build-4 no-pose: 0.160≈0.161)",
         f"  VERDICT: {'PASS — true ≪ NOOP without oracle ⇒ COMBAT AGENCY SOLVED END-TO-END IN-THESIS' if uses else 'true≈NOOP ⇒ routing/belief is the binding residual (not observability)'}",
         "=" * 90]
    print("\n".join(L))
    rd = os.path.join(os.path.dirname(HERE), "results")
    np.savez(os.path.join(rd, "combat_agency_endtoend.npz"), o_true=ot, o_noop=onp, o_cv=ocv, uses=uses, report="\n".join(L))
    print("saved results/combat_agency_endtoend.npz")


if __name__ == "__main__":
    if "--coupling" in sys.argv:
        coupling_check()
    if "--train" in sys.argv:
        train()
    if "--gate" in sys.argv:
        gate()
