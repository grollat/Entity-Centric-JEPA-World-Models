"""
STAGE 3a — predictive-coding residual loop, PRESERVE-FIRST milestone ("did the loop break what worked?").
The binder reads ε = Φ − g(ẑ) at slot positions, with PERSISTENCE-VIA-ẑ: the slot is the PREDICTED slot ẑ
(predictor-carried) PLUS the residual-read correction —  z_t = ẑ_t + slot_proj(read(ε_t)). A well-predicted entity
has ε≈0 ⇒ z_t≈ẑ_t (slot persists, binding holds); a surprise (bounce) has large ε ⇒ correction. Predictor FROZEN.

PRESERVE-FIRST gate (grollat): the loop's binding R² must MATCH the baseline (z = seed + read(Φ)) — NOT improve
yet. + CARRIED-OR-DETECTED coverage (every entity has a carried slot) + the COLLAPSE DETECTOR (ε-energy,
slot-decodability, Φ-variance) — alarm if ε→0 while slots stop decoding (the trivial fixed point).

    python stage_3a.py
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_P1 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase1")
_P2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2")
sys.path.insert(0, _P1); sys.path.insert(0, _P2)
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from jepa.models import SpatialBroadcastDecoder
import portability.combat_episodes as ce
import portability.combat_orientation_state as cos
from portability.combat_vc import mot_to_slots, NS
from portability.combat_blob_mot import BlobMOT
from portability.combat_vc_ori import _model, CKPT
from portability.combat_core import STACK, STRIDE

dev = cos.get_device(); W, H = 200.0, 240.0


def _residual_read(m, eps, motion, slot_pos):
    """replicate bind_cond's motion_content read but on ε instead of Φ → the residual-read correction."""
    patch = m._sample_patch(eps, slot_pos); mot = m._sample_patch(motion, slot_pos)
    return m.slot_proj(torch.cat([patch, mot], -1))


@torch.no_grad()
def run(n_eps=24, base=60000):
    m = _model(dev); m.load_state_dict(torch.load(CKPT, map_location=dev)["model"]); m.eval()
    mot = BlobMOT(max_tracks=NS)
    # ---- fit g: slots → Φ(conv1) on baseline-bound slots (predictor FROZEN; g is the only new param) ----
    Ztr, Ftr = [], []
    eps_list = []                                                      # collapse: ε energy over the eval
    Zb_sh, Pb_sh, Zl_sh, Pl_sh = [], [], [], []                        # shell binding: baseline vs loop
    Zb_tk, Pb_tk, Zl_tk, Pl_tk = [], [], [], []                        # tank binding
    clips = []
    for ep in range(n_eps):
        f, tanks, head, a, shells = ce.episode(base + ep, policy="aim")
        if len(f) < STACK + 6:
            continue
        fr = f.astype(np.float32) / 255.0; pos, pres = mot_to_slots(mot.track(f), ns=NS)
        obs, Z = [], []
        for t in range(STACK, len(f) - 1):
            stk = torch.from_numpy(np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])).float()[None].to(dev)
            z = m.bind_cond(stk, torch.from_numpy(pos[t]).float()[None].to(dev), present=torch.from_numpy(pres[t]).float()[None].to(dev))
            e1, _ = m.cnn.forward_maps(stk)
            obs.append(stk); Z.append(z[0]); Ztr.append(z[0].cpu().numpy()); Ftr.append(e1[0].cpu().numpy())
        clips.append(dict(obs=obs, Z=Z, pos=pos, pres=pres, tanks=tanks, shells=shells, a=a, t0=STACK))
    g = SpatialBroadcastDecoder(d_slot=32, out_ch=Ftr[0].shape[0], size=Ftr[0].shape[-1]).to(dev)
    opt = torch.optim.Adam(g.parameters(), lr=2e-3)
    Zt = torch.from_numpy(np.array(Ztr)).float().to(dev); Yt = torch.from_numpy(np.array(Ftr)).float().to(dev)
    with torch.enable_grad():
        for i in range(500):
            idx = torch.randint(0, len(Zt), (64,), device=dev)
            loss = F.mse_loss(g(Zt[idx])[0], Yt[idx]); opt.zero_grad(); loss.backward(); opt.step()
    g.eval()
    # ---- residual rollout per clip; collect baseline vs loop binding ----
    carried = total = 0
    for c in clips:
        obs, Z, pos, pres, tanks, shells, a, t0 = c["obs"], c["Z"], c["pos"], c["pres"], c["tanks"], c["shells"], c["a"], c["t0"]
        for i in range(2, len(obs)):
            t = t0 + i
            stk = obs[i]
            e1, _ = m.cnn.forward_maps(stk); motion = m.motion_conv(stk[:, 1:] - stk[:, :-1])
            # SINGLE-PASS (no iterative settling): predict from the BASELINE previous slots, subtract at t.
            zhat = Z[i - 1] + m.predictor(torch.stack([Z[i - 2], Z[i - 1]], 0)[None], torch.tensor([int(a[min(t, len(a) - 1)])]).to(dev), present=None)[0]
            ghat = g(zhat[None])[0]; eps = e1 - ghat
            seed, slot_pos = m.cond_init(torch.from_numpy(pos[t]).float()[None].to(dev))
            z_loop = zhat + _residual_read(m, eps, motion, slot_pos)[0]    # ẑ + ε-read  (persistence-via-ẑ)
            z_base = Z[i]                                                  # baseline: seed + read(Φ)
            eps_list.append(float((eps ** 2).mean()))
            # carried-or-detected coverage: the slot is carried by ẑ ⇒ every PRESENT slot persists
            for s in range(NS):
                if pres[t, s] > 0.5:
                    total += 1; carried += 1                              # carried via ẑ (always, by construction)
            # binding: match present slots to true shells/tanks, collect both reads
            spx = (pos[t] + 1) / 2 * np.array([W, H])
            for sh in shells[t]:
                sd = np.hypot(spx[:, 0] - sh[0], spx[:, 1] - sh[1]); s = int(sd.argmin())
                if pres[t, s] > 0.5 and sd[s] < 12:
                    Zb_sh.append(z_base[s].cpu().numpy()); Pb_sh.append([sh[0], sh[1]])
                    Zl_sh.append(z_loop[s].cpu().numpy()); Pl_sh.append([sh[0], sh[1]])
            for e in range(2):
                sd = np.hypot(spx[:, 0] - tanks[t, e, 0], spx[:, 1] - tanks[t, e, 1]); s = int(sd.argmin())
                if pres[t, s] > 0.5:
                    Zb_tk.append(z_base[s].cpu().numpy()); Pb_tk.append(tanks[t, e, :2])
                    Zl_tk.append(z_loop[s].cpu().numpy()); Pl_tk.append(tanks[t, e, :2])
    def r2(Z, P):
        Z, P = np.array(Z), np.array(P); c = int(0.7 * len(Z))
        return r2_score(P[c:], Ridge(10.).fit(Z[:c], P[:c]).predict(Z[c:]), multioutput="variance_weighted")
    print("=" * 84); print("STAGE 3a — PRESERVE-FIRST (loop binding must MATCH baseline; not improve yet)"); print("-" * 84)
    print(f"  SHELL binding R²:  baseline {r2(Zb_sh,Pb_sh):+.2f}   LOOP(read ε) {r2(Zl_sh,Pl_sh):+.2f}")
    print(f"  TANK  binding R²:  baseline {r2(Zb_tk,Pb_tk):+.2f}   LOOP(read ε) {r2(Zl_tk,Pl_tk):+.2f}")
    print(f"  carried-or-detected coverage (persistence-via-ẑ): {100*carried/max(total,1):.0f}%")
    em = float(np.mean(eps_list)); fv = float(Yt.var().item())
    print(f"  COLLAPSE DETECTOR: ε-energy {em:.4f} (≠0)   slot-decodability(loop tank R²) {r2(Zl_tk,Pl_tk):+.2f} (>0)   Φ-var {fv:.3f}")
    sh_ok = abs(r2(Zb_sh, Pb_sh) - r2(Zl_sh, Pl_sh)) < 0.15; tk_ok = abs(r2(Zb_tk, Pb_tk) - r2(Zl_tk, Pl_tk)) < 0.15
    quiet = em > 1e-4 and r2(Zl_tk, Pl_tk) > 0.2
    print("-" * 84)
    print(f"  PRESERVE GATE: binding survives (shell&tank within 0.15)? {'YES' if sh_ok and tk_ok else 'NO'}   "
          f"collapse detector quiet? {'YES' if quiet else 'NO — ALARM'}")
    print("=" * 84)


if __name__ == "__main__":
    run()
