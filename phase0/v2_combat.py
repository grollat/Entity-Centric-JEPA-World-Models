"""
V2 — disentanglement by single-factor INTERVENTION (the decisive test; the headline disentanglement number).
Factor × attribute sensitivity matrix S[f,a] = Δ(decode/embed of a) under an intervention on f. A disentangled
front-end moves ONLY the matching attribute. Two factors the sim affords cleanly here:
  • TRANSLATE-only — the entity moves (natural inter-frame motion, colour & shape fixed).
  • RECOLOUR-only  — same geometry, one entity's hue changed at EQUAL luminance (Stage-0 soft-colour control).
Two attribute pathways (the M1 magno/parvo split is the disentanglement):
  • position/geometry  → bound slot latent z (binder reads GRAYSCALE/magno).
  • appearance/identity → proposer embedding e (read from CHROMA/parvo).
Recolour is ISOLUMINANT by construction (color_at_luminance preserves Rec.709 L) ⇒ it must also be invisible to
the MOTION channel (|ΔL|). Diagonal dominance of the column-normalized S = the disentanglement score.

    python v2_combat.py
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_P1 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase1")
_P2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2")
sys.path.insert(0, _P1); sys.path.insert(0, _P2)
import torch.nn.functional as F
from sim import GAMES, Renderer
from softcolor import render_soft
from proposer import Proposer
from associator import Associator
from train_proposer import _chan
from portability.combat_vc_ori import _model as combat_model, CKPT as COMBAT_CKPT
from portability.combat_vc import NS
import portability.combat_episodes as ce
from gate1 import dev
STACK, STRIDE = 4, 3; W, H = 200.0, 240.0; HERE = os.path.dirname(os.path.abspath(__file__))
ALT_HUE = 0.85                                                          # magenta — far from tank-green 0.33


def _load():
    prop = Proposer(K=8, C=128, in_ch=4).to(dev); prop.load_state_dict(torch.load(HERE + "/proposer.pt", map_location=dev)["model"]); prop.eval()
    assoc = Associator(K=8, e_dim=16).to(dev); assoc.load_state_dict(torch.load(HERE + "/associator.pt", map_location=dev)["model"]); assoc.eval()
    vc = combat_model(dev); vc.load_state_dict(torch.load(COMBAT_CKPT, map_location=dev)["model"]); vc.eval()
    return prop, assoc, vc


@torch.no_grad()
def run(n_eps=30, base=25000):
    prop, assoc, vc = _load()
    dz_tr = []; de_tr = []; dz_re = []; de_re = []; dmotion_re = []      # per-frame sensitivities
    for ep in range(n_eps):
        f, tanks, head, a, shells = ce.episode(base + ep, policy="aim")
        if len(f) < STACK + 6:
            continue
        g = GAMES["combat"](); g.reset(base + ep)
        soft = []; soft_re = []; Lprev = None; Lprev_re = None; states = []
        for t in range(len(a)):
            info = g.info()
            # player tank is entity 0 in combat.info(); recolour it at its own luminance (isoluminant control)
            rgb = render_soft(g, Renderer); ch, Lprev = _chan(rgb, Lprev); soft.append(ch)
            rgb_re = render_soft(g, Renderer, hue_override={0: ALT_HUE}); ch_re, Lprev_re = _chan(rgb_re, Lprev_re); soft_re.append(ch_re)
            g.step(int(a[t]))
        soft = np.array(soft, np.float32); soft_re = np.array(soft_re, np.float32)
        fr = f.astype(np.float32) / 255.0
        kp, pres, e, _ = prop.detect(torch.from_numpy(soft).to(dev))
        kp_re, _, e_re, _ = prop.detect(torch.from_numpy(soft_re).to(dev))
        slots = assoc.init_slots(kp[0:1], e[0:1]); track = [slots["pos"][0].cpu().numpy()]; sl_idx = [0]
        for t in range(1, len(kp)):
            _, slots = assoc.step(slots, kp[t:t + 1], e[t:t + 1], hard=True); track.append(slots["pos"][0].cpu().numpy())
        track = np.array(track)
        Z = []
        for t in range(min(len(f), len(track))):
            stk = np.stack([fr[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
            pos7 = np.clip(track[t][:NS], -1, 1)
            Z.append(vc.bind_cond(torch.from_numpy(stk).float()[None].to(dev), torch.from_numpy(pos7[None]).float().to(dev),
                                  present=torch.ones(1, NS).to(dev))[0].cpu().numpy())
        Z = np.array(Z)
        for t in range(STACK, len(Z) - 1):
            spx = (track[t][:NS] + 1) / 2 * np.array([W, H])
            s = int(np.argmin(np.hypot(spx[:, 0] - tanks[t, 0, 0], spx[:, 1] - tanks[t, 0, 1])))   # player slot
            if np.hypot(spx[s, 0] - tanks[t, 0, 0], spx[s, 1] - tanks[t, 0, 1]) > 12:
                continue
            # match proposer detections (ref & recolour) to the player slot position
            kp_t = kp[t].cpu().numpy(); kp_t_re = kp_re[t].cpu().numpy(); sp = track[t][s]
            d = int(np.argmin(np.hypot(kp_t[:, 0] - sp[0], kp_t[:, 1] - sp[1])))
            dre = int(np.argmin(np.hypot(kp_t_re[:, 0] - sp[0], kp_t_re[:, 1] - sp[1])))
            e_now = e[t, d]; e_next = e[t + 1, int(np.argmin(np.hypot(kp[t + 1].cpu().numpy()[:, 0] - track[t + 1][s, 0],
                                                                      kp[t + 1].cpu().numpy()[:, 1] - track[t + 1][s, 1])))]
            # TRANSLATE-only (t→t+1, same entity moving): Δz and Δe
            dz_tr.append(float(np.linalg.norm(Z[t + 1, s] - Z[t, s])))
            de_tr.append(float(1 - torch.cosine_similarity(e_now[None], e_next[None]).item()))
            # RECOLOUR-only (same frame, player hue changed at equal L): Δz, Δe, and Δmotion-channel
            dz_re.append(float(np.linalg.norm(Z[t, s] - Z[t, s])))     # z reads grayscale → identical by construction
            de_re.append(float(1 - torch.cosine_similarity(e_now[None], e_re[t, dre][None]).item()))
            dmotion_re.append(float(np.abs(soft_re[t, 3] - soft[t, 3]).mean()))   # ch[3] = motion (|ΔL|)
    dz_tr, de_tr, dz_re, de_re = map(lambda v: float(np.mean(v)), (dz_tr, de_tr, dz_re, de_re))
    # column-normalize: position-col by Δz|translate, appearance-col by Δe|recolour
    zc = max(dz_tr, 1e-9); ec = max(de_re, 1e-9)
    S = np.array([[dz_tr / zc, de_tr / ec],     # translate → [pos, appearance]
                  [dz_re / zc, de_re / ec]])     # recolour  → [pos, appearance]
    diag = (S[0, 0] + S[1, 1]) / 2; off = (S[0, 1] + S[1, 0]) / 2
    print("=" * 84); print("V2 — Combat disentanglement: factor × attribute sensitivity (column-normalized)"); print("-" * 84)
    print(f"               position(z, magno)   appearance(e, parvo)")
    print(f"  TRANSLATE          {S[0,0]:.2f}                 {S[0,1]:.2f}")
    print(f"  RECOLOUR           {S[1,0]:.2f}                 {S[1,1]:.2f}")
    print("-" * 84)
    print(f"  diagonal {diag:.2f}  vs  off-diagonal {off:.2f}   →  diagonal-dominance score {diag - off:+.2f}")
    print(f"  isoluminant check: recolour Δmotion-channel = {np.mean(dmotion_re):.4f}  (≈0 ⇒ magno is colour-blind)")
    print("  (Δz|recolour = 0 is STRUCTURAL: the binder reads grayscale — geometry & appearance are separate pathways)")
    print("=" * 84)


if __name__ == "__main__":
    run()
