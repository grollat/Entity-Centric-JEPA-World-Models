"""
Cross-game gradient-free optimization of FusedFrontEnd's RESIDUAL tracker knobs (the category-(c) params that
resist per-frame self-calibration: gate_c, kill_small, kill_large, confirm, min_move, rho_scale). Objective is
LABEL-FREE and DOWNSTREAM — the seed exists to serve the world model, so we minimize the frozen model's
self-supervised JEPA multi-step prediction (align) error + motion-weighted reconstruction (a coverage term that
prevents the degenerate 'drop hard entities → lower align' solution). Optimized JOINTLY on Combat+Pong; Breakout
is HELD OUT (its frozen model expects phase-1 rendering → validated separately at Gate 1, the generality test).
Simple elitist ES (Gaussian mutation), no dependency. Per-game metrics are normalized by the DEFAULT-knob baseline
so both games contribute comparably.

    python -m portability.fused_frontend_optimize
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from jepa.models import EntityJEPA
import portability.combat_orientation_state as cos
import portability.combat_episodes as ce
from portability.pong_episodes import episode as pong_ep
from portability.combat_vc import mot_to_slots, NS
from portability.combat_vc_ori import _model as combat_model, CKPT as COMBAT_CKPT
from portability.fused_frontend import FusedFrontEnd
from portability.combat_core import STACK, STRIDE, NSTEPS

dev = cos.get_device(); MAXF = 120; NWIN = 10
# residual knobs: (name, lo, hi, is_int)
KNOBS = [("gate_c", 2.0, 8.0, False), ("kill_small", 1, 8, True), ("kill_large", 8, 24, True),
         ("confirm", 1, 4, True), ("min_move", 0.0, 6.0, False), ("rho_scale", 0.5, 1.5, False)]
DEFAULT = np.array([4.0, 2, 16, 3, 3.0, 1.0])


def _load_pong():
    m = EntityJEPA(num_slots=5, d_slot=32, num_actions=4, in_frames=STACK, use_decoder=True,
                   pred_window=2, conditional=True, n_dynamic=3, motion_content=True).to(dev)
    # strict=False: the Pong ckpt predates ori_mlp (created whenever conditional=True); it is INERT for Pong
    # (bind_cond is called with ori=None ⇒ ori_mlp never runs), so the random-init ori_mlp params don't matter.
    m.load_state_dict(torch.load(os.path.join(os.path.dirname(COMBAT_CKPT), "entity_jepa_pong.pt"),
                                 map_location=dev)["model"], strict=False); m.eval(); return m


def _frames(game, n_eps, base):
    out = []
    for ep in range(n_eps):
        if game == "combat":
            f, _, _, a, _ = ce.episode(base + ep, policy="aim")
        else:
            f, _, a = pong_ep(base + ep)
        if len(f) >= STACK + NSTEPS * STRIDE + 2:
            out.append((f[:MAXF], np.asarray(a)[:MAXF]))
    return out


@torch.no_grad()
def _game_loss(model, fe, frames, variable):
    """mean (align + recon), label-free, over sampled windows. variable=True → Combat (present mask)."""
    aligns, recons = [], []
    for f, a in frames:
        fr = f.astype(np.float32) / 255.0
        if variable:
            pos, pres = mot_to_slots(fe.track(f), ns=NS)
        else:
            pos = fe.seed_positions(f, a, 3); pres = None
        T = len(f); ts = np.linspace(STACK, T - 1 - NSTEPS * STRIDE, NWIN).astype(int)
        ts = [t for t in ts if t >= STACK and t + NSTEPS * STRIDE < T]
        if not ts:
            continue
        obs = np.stack([np.stack([np.stack([fr[max(0, t + j * STRIDE - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
                                  for j in range(NSTEPS + 1)]) for t in ts])          # (B,L+1,STACK,H,W)
        P = np.stack([pos[[min(t + j * STRIDE, T - 1) for j in range(NSTEPS + 1)]] for t in ts])  # (B,L+1,K,2)
        PR = (np.stack([pres[[min(t + j * STRIDE, T - 1) for j in range(NSTEPS + 1)]] for t in ts])
              if variable else None)
        act = np.stack([[a[min(t + j * STRIDE, len(a) - 1)] for j in range(NSTEPS)] for t in ts])
        B, Lp1 = obs.shape[0], obs.shape[1]
        ob = torch.from_numpy(obs).float().to(dev); pp = torch.from_numpy(P).float().to(dev)
        prt = torch.from_numpy(PR).float().to(dev) if variable else None
        at = torch.from_numpy(act).to(dev)
        z = [model.bind_cond(ob[:, i], pp[:, i], present=(prt[:, i] if variable else None)) for i in range(Lp1)]
        d = z[0].shape[-1]; allz = torch.stack(z, 1).detach()
        sig = (allz[:, 1:] - allz[:, :-1]).reshape(-1, d).std(0).clamp_min(1e-3)
        win = [z[0], z[1]]; al = 0.0; wsum = 0.0
        for i in range(2, Lp1):
            out = model.predictor(torch.stack(win, 1), at[:, i - 1], present=(prt[:, i - 1] if variable else None))
            zhat = win[-1] + out; e = (((zhat - z[i].detach()) / sig) ** 2).mean(-1)        # (B,K)
            if variable:
                al += float((e * prt[:, i]).sum()); wsum += float(prt[:, i].sum())
            else:
                al += float(e.mean()); wsum += 1.0
            win = [win[1], zhat]
        aligns.append(al / max(wsum, 1e-6))
        # MOTION-WEIGHTED recon (not plain MSE): upweights MOVING pixels ~500× ⇒ a shell (small, fast) that the
        # front-end fails to track has no slot → the decoder can't reconstruct it → big penalty. Label-free
        # (motion is self-supervised) shell/transient COVERAGE pressure, so the ES can't trade shells away.
        rec = cos.motion_weighted_recon_loss(model.decoder(z[0])[0], ob[:, 0], 500.0)
        recons.append(float(rec))
    return float(np.mean(aligns)) if aligns else 1e3, float(np.mean(recons)) if recons else 1e3


def objective(vec, models, frames, base):
    kw = {KNOBS[i][0]: (int(round(vec[i])) if KNOBS[i][3] else float(vec[i])) for i in range(len(KNOBS))}
    fe = FusedFrontEnd(**kw)
    ac, rc = _game_loss(models["combat"], fe, frames["combat"], True)
    ap, rp = _game_loss(models["pong"], fe, frames["pong"], False)
    # normalized by baseline; recon (the shell/transient COVERAGE term) weighted 2× so the ES can't trade
    # coverage for a marginal align gain (the failure mode of the plain-MSE objective: it dropped shells).
    j = (ac / base["ca"] + 2 * rc / base["cr"] + ap / base["pa"] + 2 * rp / base["pr"]) / 6.0
    return j, dict(combat_align=ac, combat_recon=rc, pong_align=ap, pong_recon=rp)


def run(gens=6, pop=6, sigma0=0.35, seed_base=40000):
    models = {"combat": combat_model(dev), "pong": _load_pong()}
    models["combat"].load_state_dict(torch.load(COMBAT_CKPT, map_location=dev)["model"]); models["combat"].eval()
    frames = {"combat": _frames("combat", 3, seed_base), "pong": _frames("pong", 3, seed_base + 500)}
    fe0 = FusedFrontEnd()
    ca, cr = _game_loss(models["combat"], fe0, frames["combat"], True)
    pa, pr = _game_loss(models["pong"], fe0, frames["pong"], False)
    base = dict(ca=ca, cr=cr, pa=pa, pr=pr)
    print(f"baseline (default knobs): combat align {ca:.2f} recon {cr:.3f} | pong align {pa:.2f} recon {pr:.3f}", flush=True)
    lo = np.array([k[1] for k in KNOBS]); hi = np.array([k[2] for k in KNOBS]); rng_ = hi - lo
    best = DEFAULT.copy(); bj, _ = objective(best, models, frames, base); bestj = bj
    print(f"gen 0  J(default)={bestj:.3f}", flush=True)
    rs = np.random.RandomState(0)
    for g in range(1, gens + 1):
        cands = [np.clip(best + sigma0 * rng_ * rs.randn(len(KNOBS)), lo, hi) for _ in range(pop)]
        for c in cands:
            j, info = objective(c, models, frames, base)
            if j < bestj:
                bestj = j; best = c.copy(); bestinfo = info
        sigma0 *= 0.85
        kw = {KNOBS[i][0]: (int(round(best[i])) if KNOBS[i][3] else round(float(best[i]), 2)) for i in range(len(KNOBS))}
        print(f"gen {g}  best J={bestj:.3f}  {kw}", flush=True)
    kw = {KNOBS[i][0]: (int(round(best[i])) if KNOBS[i][3] else round(float(best[i]), 2)) for i in range(len(KNOBS))}
    print("=" * 80); print(f"OPTIMIZED KNOBS (cross-game Combat+Pong, Breakout held out): {kw}")
    print(f"  J {bestj:.3f} vs default 1.000  | {bestinfo if 'bestinfo' in dir() else ''}")
    print("=" * 80)
    np.savez(os.path.join(os.path.dirname(os.path.dirname(COMBAT_CKPT)), "results", "fused_frontend_knobs.npz"),
             knobs=kw, J=bestj, default=DEFAULT, baseline=base)
    return kw


if __name__ == "__main__":
    run()
