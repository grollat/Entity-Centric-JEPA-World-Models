"""
Combat build-7 deliverable 1 — MULTI-STEP orientation rollout for the head (its real value test). 1-step aggregate
is a near-oracle baseline (CV copies the last observed Δo); the head's edge is over a horizon that SPANS A TURN,
where CV compounds the wrong pre-turn angular velocity and the action-driven head anticipates. Pixels-only: the
head integrates o from the pixel read (o ← o + predict_ori(o, a, route)); NO slots/readout. Scored in o-tensor
space (cos to true pixel o), sliced PRE-ONSET (not turning at t0 but a LEFT/RIGHT occurs within the horizon) vs
aggregate, per seed band, head vs CV.

    python -m portability.combat_head_rollout
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
from sim import LEFT, RIGHT
import portability.combat_orientation_state as cos
import portability.combat_episodes as ce
from portability.combat_redundancy import _render2x
from portability.combat_agency_endtoend import belief_and_ori, _player_slot
from portability.combat_core import _model_head, STACK, STRIDE, N_DYNAMIC

HERE = os.path.dirname(os.path.abspath(__file__)); HEAD_CKPT = os.path.join(HERE, "entity_jepa_combat_head.pt")
dev = cos.get_device(); seed = cos.cc._seed(dev)
cosfn = lambda u, v: float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v))) if np.linalg.norm(u) > 1e-6 and np.linalg.norm(v) > 1e-6 else np.nan


@torch.no_grad()
def roll_band(m, base, n_eps=16, Hroll=4):
    mh = [[] for _ in range(Hroll)]; ch = [[] for _ in range(Hroll)]      # aggregate: head, CV cos
    mo = [[] for _ in range(Hroll)]; co = [[] for _ in range(Hroll)]      # pre-onset slice
    for ep, (f, tanks, head, a, sh) in enumerate(ce.load_episodes(n_eps, base, decorrelate=True, turn_rich=True)):
        if len(f) < STACK + (Hroll + 2) * STRIDE:
            continue
        fr = f.astype(np.float32) / 255.0; sp = seed.seed_positions(fr, a, N_DYNAMIC); g2 = _render2x(base + ep, a)
        route, ori, P = belief_and_ori(sp, g2, a); ps = _player_slot(sp, tanks)
        dthtrue = np.abs(np.concatenate([[0], np.diff(np.unwrap(head[:, 0]))]))
        ts = list(range(STACK, len(f) - 1 - Hroll * STRIDE, STRIDE))
        for t0 in ts:
            s = ps[t0]
            o_int = ori[t0, :N_DYNAMIC].copy(); run_do = ori[t0, :N_DYNAMIC] - ori[max(t0 - STRIDE, 0), :N_DYNAMIC]
            o_cv0 = ori[t0, s].copy(); dcv = ori[t0, s] - ori[max(t0 - STRIDE, 0), s]
            # pre-onset: not turning at t0, but a rotate action lands within the horizon
            acts_h = [int(a[min(t0 + h * STRIDE, len(a) - 1)]) for h in range(Hroll)]
            pre_onset = (dthtrue[min(t0, len(dthtrue) - 1)] <= 0.05) and any(x in (LEFT, RIGHT) for x in acts_h)
            for h in range(Hroll):
                th = min(t0 + h * STRIDE, len(a) - 1); act = int(a[th])
                r = torch.from_numpy(route[min(th, len(route) - 1)]).float()[None].to(dev)
                do = m.predict_ori(torch.from_numpy(o_int).float()[None].to(dev), torch.tensor([act]).to(dev),
                                   route=r, do_prev=torch.from_numpy(run_do).float()[None].to(dev))[0, :N_DYNAMIC].cpu().numpy()
                o_int = o_int + do; run_do = do
                o_cv = o_cv0 + (h + 1) * dcv
                true_o = ori[min(t0 + (h + 1) * STRIDE, len(ori) - 1), s]
                if np.linalg.norm(true_o) < 1e-4:
                    continue
                mc = cosfn(o_int[s], true_o); cc = cosfn(o_cv, true_o)
                mh[h].append(mc); ch[h].append(cc)
                if pre_onset:
                    mo[h].append(mc); co[h].append(cc)
    agg = [(float(np.nanmedian(mh[h])), float(np.nanmedian(ch[h])), len(mh[h])) for h in range(Hroll)]
    ons = [(float(np.nanmedian(mo[h])), float(np.nanmedian(co[h])), len(mo[h])) for h in range(Hroll)]
    return agg, ons


def run():
    m = _model_head(dev); m.load_state_dict(torch.load(HEAD_CKPT, map_location=dev)["model"]); m.eval()
    bands = [6000, 8000, 10000, 12000]; Hroll = 4
    AGG = np.zeros((Hroll, 2)); ONS = np.zeros((Hroll, 2)); non = 0
    L = ["=" * 88, "BUILD-7 HEAD — MULTI-STEP orientation rollout (cos to true pixel o), stride-%d, head vs CV" % STRIDE, "-" * 88]
    for tb in bands:
        agg, ons = roll_band(m, tb)
        for h in range(Hroll):
            AGG[h] += [agg[h][0], agg[h][1]]; ONS[h] += [ons[h][0], ons[h][1]]
        non += ons[0][2]
    AGG /= len(bands); ONS /= len(bands)
    L.append("AGGREGATE (all starts) — head / CV cos per horizon:")
    L.append("   h:   " + "".join(f"{h+1:>8}" for h in range(Hroll)))
    L.append("   head:" + "".join(f"{AGG[h,0]:>+8.2f}" for h in range(Hroll)))
    L.append("   CV:  " + "".join(f"{AGG[h,1]:>+8.2f}" for h in range(Hroll)))
    L.append("-" * 88)
    L.append(f"PRE-ONSET starts (not turning at t0, turn lands within horizon; ~{non} starts) — the head's edge:")
    L.append("   h:   " + "".join(f"{h+1:>8}" for h in range(Hroll)))
    L.append("   head:" + "".join(f"{ONS[h,0]:>+8.2f}" for h in range(Hroll)))
    L.append("   CV:  " + "".join(f"{ONS[h,1]:>+8.2f}" for h in range(Hroll)))
    L.append("-" * 88)
    won = all(ONS[h, 0] > ONS[h, 1] for h in range(Hroll))
    L.append(f"   → head beats CV through the turn at EVERY horizon? {'YES' if won else 'NO'} "
             f"(mean head−CV pre-onset {np.mean(ONS[:,0]-ONS[:,1]):+.2f})")
    L.append("=" * 88)
    print("\n".join(L))
    np.savez(os.path.join(os.path.dirname(HERE), "results", "combat_head_rollout.npz"),
             report="\n".join(L), agg=AGG, onset=ONS)
    print("saved results/combat_head_rollout.npz")


if __name__ == "__main__":
    run()
