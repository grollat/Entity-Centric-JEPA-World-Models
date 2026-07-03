"""
STAGE P0 — predictive-coding precheck (cheapest, decisive; runs BEFORE any loop training). Using the EXISTING
trained Combat predictor + a quickly-fit top-down head g on FROZEN everything else: render ĝ_t = g(ẑ_t) (ẑ_t =
the predictor's forecast from t−1 slots), compute the residual ε_t = Φ_t − g(ẑ_t), and MEASURE — does ε energy
CONCENTRATE on movers and is it SPARSER / higher-contrast than raw Φ? Sweep Φ = conv1 (high-res, local, matches
the binder's read) vs conv2 (deeper, smears).

GATE P0: ε is demonstrably sparser + mover-concentrated than Φ. If not, conv1 is the wrong target — fix BEFORE
building the loop (Stage 3). Validates the whole predictive direction for the price of one fit.

    python stage_p0.py
"""
from __future__ import annotations
import os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_P1 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase1")
_P2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2")
sys.path.insert(0, _P1); sys.path.insert(0, _P2)
from jepa.models import SpatialBroadcastDecoder
import portability.combat_episodes as ce
import portability.combat_orientation_state as cos
from portability.combat_vc import mot_to_slots, NS
from portability.combat_blob_mot import BlobMOT
from portability.combat_vc_ori import _model, CKPT
from portability.combat_core import STACK, STRIDE

dev = cos.get_device(); W, H = 200.0, 240.0


def gini(x):
    x = np.sort(np.abs(x).ravel()); n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


@torch.no_grad()
def _collect(m, n_eps=24, base=50000):
    """per frame: conv1 Φ1, deep Φ2, bound slots z, action, mover-cell mask (20×20, from TRUE moving entities)."""
    mot = BlobMOT(max_tracks=NS); data = []
    for ep in range(n_eps):
        f, tanks, head, a, shells = ce.episode(base + ep, policy="aim")
        if len(f) < STACK + 4:
            continue
        fr = f.astype(np.float32) / 255.0; pos, pres = mot_to_slots(mot.track(f), ns=NS)
        Z, F1, F2, MOV = [], [], [], []
        prev_t = {}
        for t in range(STACK, len(f) - 1):
            stk = torch.from_numpy(np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])).float()[None].to(dev)
            e1, e2 = m.cnn.forward_maps(stk)
            z = m.bind_cond(stk, torch.from_numpy(pos[t]).float()[None].to(dev), present=torch.from_numpy(pres[t]).float()[None].to(dev))
            Z.append(z[0].cpu().numpy()); F1.append(e1[0].cpu().numpy()); F2.append(e2[0].cpu().numpy())
            g1 = e1.shape[-1]
            mov = np.zeros((g1, g1), np.float32)
            ents = [(tanks[t, 0], tanks[t - 1, 0]), (tanks[t, 1], tanks[t - 1, 1])] + \
                   [((s[0], s[1]), (s[0] - s[2], s[1] - s[3])) for s in shells[t]]
            for (cur, prv) in ents:
                if np.hypot(cur[0] - prv[0], cur[1] - prv[1]) > 1.0:                  # moving entity
                    cx = int(np.clip(cur[0] / W * g1, 0, g1 - 1)); cy = int(np.clip(cur[1] / H * g1, 0, g1 - 1))
                    mov[max(0, cy - 1):cy + 2, max(0, cx - 1):cx + 2] = 1.0
            MOV.append(mov)
        data.append(dict(Z=np.array(Z), F1=np.array(F1), F2=np.array(F2), MOV=np.array(MOV),
                         a=np.array([a[min(t, len(a) - 1)] for t in range(STACK, len(f) - 1)])))
    return data


def _fit_g(Ztr, Ftr, out_ch, size, steps=400):
    g = SpatialBroadcastDecoder(d_slot=32, out_ch=out_ch, size=size).to(dev)
    opt = torch.optim.Adam(g.parameters(), lr=2e-3)
    Z = torch.from_numpy(Ztr).float().to(dev); Y = torch.from_numpy(Ftr).float().to(dev)
    for i in range(steps):
        idx = torch.randint(0, len(Z), (64,), device=dev)
        recon = g(Z[idx])[0]
        loss = F.mse_loss(recon, Y[idx]); opt.zero_grad(); loss.backward(); opt.step()
    return g


@torch.no_grad()
def _energy_map(t):  # (C,h,w) → per-cell energy (h,w)
    return (t ** 2).sum(0)


def run():
    m = _model(dev); m.load_state_dict(torch.load(CKPT, map_location=dev)["model"]); m.eval()
    data = _collect(m); cut = int(0.7 * len(data))
    print("=" * 84); print(f"STAGE P0 — predictive-coding precheck (Combat, {len(data)} eps)"); print("-" * 84)
    for tag, key in [("conv1", "F1"), ("conv2(deep)", "F2")]:
        Ztr = np.concatenate([d["Z"] for d in data[:cut]]); Ftr = np.concatenate([d[key] for d in data[:cut]])
        size = Ftr.shape[-1]; out_ch = Ftr.shape[1]
        g = _fit_g(Ztr, Ftr, out_ch, size); g.eval()
        conc_eps, conc_phi, gini_eps, gini_phi, static_ratio = [], [], [], [], []
        torch.set_grad_enabled(False)
        for d in data[cut:]:
            Z = torch.from_numpy(d["Z"]).float().to(dev); Phi = torch.from_numpy(d[key]).float().to(dev)
            present = None
            # predicted slots ẑ_t = z_{t-1} + predictor([z_{t-2},z_{t-1}], a_{t-1})
            for t in range(2, len(Z)):
                win = torch.stack([Z[t - 2], Z[t - 1]], 0)[None]
                zhat = Z[t - 1] + m.predictor(win, torch.tensor([int(d["a"][t - 1])]).to(dev), present=None)[0]
                recon = g(zhat[None])[0]                                       # (1, C, s, s)
                eps = (Phi[t] - recon[0]).cpu().numpy()
                phi = Phi[t].cpu().numpy(); mov = d["MOV"][t]
                em = _energy_map(torch.from_numpy(eps)).numpy(); pm = _energy_map(torch.from_numpy(phi)).numpy()
                if mov.shape != em.shape:                                     # conv2 deep map is coarser → resize mask
                    from scipy.ndimage import zoom
                    mov = (zoom(mov, (em.shape[0] / mov.shape[0], em.shape[1] / mov.shape[1]), order=0) > 0.5).astype(np.float32)
                if mov.sum() > 0 and (1 - mov).sum() > 0:
                    conc_eps.append(em[mov > 0].mean() / (em[mov == 0].mean() + 1e-6))
                    conc_phi.append(pm[mov > 0].mean() / (pm[mov == 0].mean() + 1e-6))
                # FIELD-CANCELLATION (caution #2): on STATIC STRUCTURE cells (high-Φ AND non-mover = walls/bricks),
                # is ε ≪ Φ? — the entity-vs-field payoff needs ε to VANISH there (g predicts the field), not just
                # movers to be amplified. ratio ≪ 1 ⇒ field cancelled in ε ⇒ field leaves the entity path.
                field = (pm > np.percentile(pm, 75)) & (mov == 0)
                if field.sum() > 0:
                    static_ratio.append(em[field].mean() / (pm[field].mean() + 1e-6))
                gini_eps.append(gini(em)); gini_phi.append(gini(pm))
        torch.set_grad_enabled(True)
        ce_, cp_ = np.mean(conc_eps), np.mean(conc_phi); ge_, gp_ = np.mean(gini_eps), np.mean(gini_phi)
        sr = np.median(static_ratio) if static_ratio else float("nan")
        print(f"  Φ={tag:11s}  mover-concentration: ε {ce_:.2f}× vs Φ {cp_:.2f}×   |   sparsity(Gini): ε {ge_:.2f} vs Φ {gp_:.2f}")
        print(f"  {'':13s}  FIELD-CANCELLATION on static structure: ε/Φ = {sr:.2f}  ({'CANCELLED ✓' if sr < 0.4 else 'NOT cancelled — g does not predict the field'})")
    print("-" * 84)
    print("  GATE P0 PASS iff ε mover-concentration > Φ AND ε Gini > Φ Gini (esp. conv1).")
    print("=" * 84)


if __name__ == "__main__":
    run()
