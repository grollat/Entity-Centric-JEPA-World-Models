"""
V2 (orientation cell) — the HEADLINE disentanglement: does ROTATE-only move ONLY orientation and TRANSLATE-only
move ONLY position? This is the one cell where the architecture could LEAK (build-8 found z carries some
orientation, cos 0.72) — so it's the claim that has to be EARNED, not assumed. Clean single-factor interventions
the combat sim affords exactly:
  • ROTATE-only   — player driven by LEFT (turn in place): heading sweeps, position FIXED.
  • TRANSLATE-only — player driven by UP (drive along a fixed heading): position sweeps, heading FIXED.
Two channels: position → bound slot z (binder, grayscale geometry);  orientation → the M2 foveal pose field o.
S[factor, channel] = variance of that channel's DECODE during the rollout where the factor varies; column-
normalized. Disentangled ⇒ diagonal dominance (rotate drives o-decode not z-position; translate the reverse).
Also reports V1's orientation-ENCODING R² (decode true heading-axis from o) on natural episodes.

    python v2_pose.py
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_P1 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase1")
_P2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2")
sys.path.insert(0, _P1); sys.path.insert(0, _P2)
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sim import Renderer
from sim.combat import CombatCore, CombatConfig
from sim.core import NOOP, UP, LEFT
from softcolor import render_soft
from proposer import Proposer
from associator import Associator
from train_proposer import _chan
from foveal import FovealPose
from portability.combat_vc_ori import _model as combat_model, CKPT as COMBAT_CKPT
from portability.combat_vc import NS
import portability.combat_episodes as ce
from gate1 import dev
STACK, STRIDE = 4, 3; W, H = 200.0, 240.0; HERE = os.path.dirname(os.path.abspath(__file__))
HIRES = 168                                                            # foveal patch needs resolution (tiny tank @84)
POSE = FovealPose(R=16.0, res=HIRES)                                   # native-gray region-grow + 3rd-moment skew


def _load():
    prop = Proposer(K=8, C=128, in_ch=4).to(dev); prop.load_state_dict(torch.load(HERE + "/proposer.pt", map_location=dev)["model"]); prop.eval()
    assoc = Associator(K=8, e_dim=16).to(dev); assoc.load_state_dict(torch.load(HERE + "/associator.pt", map_location=dev)["model"]); assoc.eval()
    vc = combat_model(dev); vc.load_state_dict(torch.load(COMBAT_CKPT, map_location=dev)["model"]); vc.eval()
    return prop, assoc, vc


@torch.no_grad()
def _pipeline(prop, assoc, vc, soft, gray):
    """soft (T,4,84,84), gray (T,84,84) → per-frame (track positions (T,NS,2)-norm, Z (T,NS,32))."""
    kp, pres, e, _ = prop.detect(torch.from_numpy(soft).to(dev))
    slots = assoc.init_slots(kp[0:1], e[0:1]); track = [slots["pos"][0].cpu().numpy()]
    for t in range(1, len(soft)):
        _, slots = assoc.step(slots, kp[t:t + 1], e[t:t + 1], hard=True); track.append(slots["pos"][0].cpu().numpy())
    track = np.array(track); Z = []
    for t in range(len(soft)):
        stk = np.stack([gray[max(0, t - (STACK - 1 - k) * STRIDE)] for k in range(STACK)])
        pos7 = np.clip(track[t][:NS], -1, 1)
        Z.append(vc.bind_cond(torch.from_numpy(stk).float()[None].to(dev), torch.from_numpy(pos7[None]).float().to(dev),
                              present=torch.ones(1, NS).to(dev))[0].cpu().numpy())
    return track[:, :NS], np.array(Z)


def _roll(seed, actions_fn, T=34):
    """drive CombatCore with a scripted PLAYER action per step → soft(84) + gray(84) + softhi(HIRES) for foveal
    + true player (pos,heading)."""
    g = CombatCore(CombatConfig(opp_independent=True)); g.reset(seed)
    soft = []; gray = []; grayhi = []; ppos = []; phead = []; Lprev = None
    for t in range(T):
        e0 = g.info()["entities"][0]; ppos.append([e0.x, e0.y]); phead.append(e0.heading)
        rgb = render_soft(g, Renderer); ch, Lprev = _chan(rgb, Lprev); soft.append(ch)
        gray.append(Renderer(g, 84, 84, grayscale=True).render().astype(np.float32) / 255.0)
        grayhi.append(Renderer(g, HIRES, HIRES, grayscale=True).render().astype(np.float32) / 255.0)   # foveal pose
        g.step(actions_fn(t))
    return (np.array(soft, np.float32), np.array(gray, np.float32), np.array(grayhi, np.float32),
            np.array(ppos, np.float32), np.array(phead, np.float32))


@torch.no_grad()
def _fit_decoders(prop, assoc, vc, n_eps=24, base=27000):
    """global pos-decoder (z→xy) and ori-decoder (o→[cos2θ,sin2θ]) on natural aim episodes (both vary)."""
    Z = []; PXY = []; O = []; CH = []
    for ep in range(n_eps):
        f, tanks, head, a, shells = ce.episode(base + ep, policy="aim")
        if len(f) < STACK + 6:
            continue
        g = CombatCore(CombatConfig(opp_independent=True)); g.reset(base + ep)
        soft = []; grayhi = []; Lprev = None
        for t in range(len(a)):
            rgb = render_soft(g, Renderer); ch, Lprev = _chan(rgb, Lprev); soft.append(ch)
            grayhi.append(Renderer(g, HIRES, HIRES, grayscale=True).render().astype(np.float32) / 255.0)
            g.step(int(a[t]))
        soft = np.array(soft, np.float32); grayhi = np.array(grayhi, np.float32); gray = f.astype(np.float32) / 255.0
        track, Zt = _pipeline(prop, assoc, vc, soft, gray)
        for t in range(STACK, min(len(f), len(track)) - 1):
            spx = (track[t] + 1) / 2 * np.array([W, H])
            for e2 in range(2):                                       # both tanks (heading varies on both)
                s = int(np.argmin(np.hypot(spx[:, 0] - tanks[t, e2, 0], spx[:, 1] - tanks[t, e2, 1])))
                if np.hypot(spx[s, 0] - tanks[t, e2, 0], spx[s, 1] - tanks[t, e2, 1]) > 12:
                    continue
                o, valid, _ = POSE.read(grayhi[t], track[t, s:s + 1])
                if not valid[0]:
                    continue
                Z.append(Zt[t, s]); PXY.append(tanks[t, e2]); O.append(o[0])
                CH.append([np.cos(head[t, e2]), np.sin(head[t, e2])])   # FULL heading (the skew read is full-360)
    Z = np.array(Z); PXY = np.array(PXY); O = np.array(O); CH = np.array(CH); c = int(0.7 * len(Z))
    pos_dec = Ridge(10.).fit(Z[:c], PXY[:c]); ori_dec = Ridge(1.0).fit(O[:c], CH[:c])
    ori_r2 = r2_score(CH[c:], ori_dec.predict(O[c:]), multioutput="variance_weighted")
    return pos_dec, ori_dec, ori_r2, len(Z)


@torch.no_grad()
def run(n_eps=16, base=28000):
    prop, assoc, vc = _load()
    pos_dec, ori_dec, ori_r2, nfit = _fit_decoders(prop, assoc, vc)
    var = {"rotate": [[], []], "translate": [[], []]}                 # [pos-decode(z) series, ori-decode series]
    cvar = {"rotate": [], "translate": []}                            # stabilized-centroid (build-5) position-field
    trkvar = {"rotate": [], "translate": []}; truevar = {"rotate": [], "translate": []}
    acts = {"rotate": lambda t: LEFT, "translate": lambda t: UP}
    for ep in range(n_eps):
        for mode, fn in acts.items():
            soft, gray, grayhi, ppos, phead = _roll(base + ep, fn)
            track, Z = _pipeline(prop, assoc, vc, soft, gray)
            pd = []; od = []; trk = []; tru = []; pdc = []
            for t in range(STACK, len(soft) - 1):
                spx = (track[t] + 1) / 2 * np.array([W, H])
                s = int(np.argmin(np.hypot(spx[:, 0] - ppos[t, 0], spx[:, 1] - ppos[t, 1])))   # player slot
                if np.hypot(spx[s, 0] - ppos[t, 0], spx[s, 1] - ppos[t, 1]) > 14:
                    continue
                o, valid, ctr = POSE.read(grayhi[t], track[t, s:s + 1])
                if not valid[0]:
                    continue
                pd.append(pos_dec.predict(Z[t, s][None])[0]); od.append(ori_dec.predict(o[0][None])[0])
                pdc.append((ctr[0] + 1) / 2 * np.array([W, H]))         # STABILIZED region-grow centroid (build-5)
                trk.append(spx[s]); tru.append(ppos[t])                # tracked slot px vs TRUE player px
            if len(pd) > 4:
                var[mode][0].append(np.var(np.array(pd), 0).sum())     # total variance of pos-decode (z latent)
                var[mode][1].append(np.var(np.array(od), 0).sum())     # total variance of ori-decode
                cvar[mode].append(np.var(np.array(pdc), 0).sum())      # stabilized-centroid position field
                trkvar[mode].append(np.var(np.array(trk), 0).sum()); truevar[mode].append(np.var(np.array(tru), 0).sum())
    pos_tr = np.mean(var["translate"][0]); ori_tr = np.mean(var["translate"][1])
    pos_ro = np.mean(var["rotate"][0]); ori_ro = np.mean(var["rotate"][1])
    pc = max(pos_tr, 1e-9); oc = max(ori_ro, 1e-9)                     # column-normalize: pos by translate, ori by rotate
    S = np.array([[pos_tr / pc, ori_tr / oc],                          # TRANSLATE → [pos, ori]
                  [pos_ro / pc, ori_ro / oc]])                          # ROTATE    → [pos, ori]
    diag = (S[0, 0] + S[1, 1]) / 2; off = (S[0, 1] + S[1, 0]) / 2
    print("=" * 84); print(f"V2 orientation cell — pose disentanglement (M2 foveal head; {nfit} fit reads)"); print("-" * 84)
    print(f"  V1 orientation ENCODING: decode true heading-axis from o → R² {ori_r2:+.2f}  (ENCODED iff ≫0)")
    print("-" * 84)
    print(f"               position(z, magno)   orientation(o, M2 pose)")
    print(f"  TRANSLATE          {S[0,0]:.2f}                 {S[0,1]:.2f}")
    print(f"  ROTATE             {S[1,0]:.2f}                 {S[1,1]:.2f}")
    print(f"  diagonal {diag:.2f} vs off-diagonal {off:.2f}  →  diagonal-dominance {diag - off:+.2f}")
    print("-" * 84)
    print(f"  ROTATE→position leak is NOT representational: TRUE player-px var rotate {np.mean(truevar['rotate']):.1f} vs "
          f"translate {np.mean(truevar['translate']):.1f}  (tank genuinely FIXED under rotate)")
    print(f"     proposer keypoint ORBITS the barrel: tracked-px var rotate {np.mean(trkvar['rotate']):.1f} vs translate "
          f"{np.mean(trkvar['translate']):.1f}  (build-5 artifact); z also carries rotating appearance (build-8)")
    print("-" * 84)
    # CLEAN FIELD-LEVEL matrix: position = build-5 stabilized region-grow CENTROID (the proposer's correct extended-
    # entity position) instead of the orbiting keypoint / appearance-mixed z latent.
    pos_tr2 = np.mean(cvar["translate"]); pos_ro2 = np.mean(cvar["rotate"]); pc2 = max(pos_tr2, 1e-9)
    Sc = np.array([[pos_tr2 / pc2, ori_tr / oc], [pos_ro2 / pc2, ori_ro / oc]])
    dd = (Sc[0, 0] + Sc[1, 1]) / 2 - (Sc[0, 1] + Sc[1, 0]) / 2
    print(f"  FIELD-LEVEL (position = stabilized centroid p-field, orientation = o-field):")
    print(f"    TRANSLATE  pos {Sc[0,0]:.2f}  ori {Sc[0,1]:.2f}   |   ROTATE  pos {Sc[1,0]:.2f}  ori {Sc[1,1]:.2f}"
          f"   →  diagonal-dominance {dd:+.2f}")
    print("=" * 84)


if __name__ == "__main__":
    run()
