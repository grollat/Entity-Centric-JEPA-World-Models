"""
D1 + D2 (non-invasive) — is the right thing in the Combat perceived state, and which perception link fails?
Scored ONLY against eval-only groundtruth (config.role_slots); never seeds anything. Replicates the deployed
mover selection (perceived_state: present>0.5, screen-y order, top-KG) to measure it, without editing shared code.

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python combat_investigation/diag_perception.py
"""
from __future__ import annotations
import os, sys, math
import numpy as np
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, "phase0"), os.path.join(_ROOT, "phase1"), os.path.join(_ROOT, "phase2"),
           os.path.join(_ROOT, "phase4"), os.path.join(_ROOT, "full_architecture")):
    sys.path.insert(0, _p)
import config as C
import perception as P
import perceived_state as PS
import perceived_controller as PC
from perceived_state import _effector_channel, _heading, KG
from simulator import GAMES, Renderer
from softcolor import render_soft
from train_proposer import _chan

dev = PC.dev; NS = C.NS["combat"]; MATCH = 8.0; EFF_MATCH = 6.0


def _gt(info):
    """eval-only groundtruth px: effector(0), opponent(1), shells(2..) — only present ones."""
    posn, pres = C.role_slots(info, NS, "combat")
    px = np.stack([(posn[:, 0] + 1) / 2 * 84, (posn[:, 1] + 1) / 2 * 84], -1)
    return px, pres


def roll(n_eps=8, base=6000):
    """teacher+exploration episodes; per frame keep M1, detections, true heading, and the groundtruth roles."""
    A = PC.NR.ADAPT["combat"]; eps = []
    for ep in range(n_eps):
        g = GAMES["combat"](); g.reset(base + ep); rng = np.random.default_rng(base + ep); info = g.info()
        M1, PXK, PRK, EK, ACT, GTP, GTPR, TH = [], [], [], [], [], [], [], []; Lprev = None
        for t in range(500):
            m1, Lprev = _chan(render_soft(g, Renderer), Lprev)
            kp, pres, e = P.detect("combat", m1, dev); px = (kp + 1) / 2 * 84
            gp, gpr = _gt(info)
            M1.append(m1); PXK.append(px); PRK.append(pres); EK.append(e); TH.append(float(g.pth))
            GTP.append(gp); GTPR.append(gpr)
            a = A["heur"](g, info, rng) if rng.random() > 0.4 else int(rng.choice(A["acts"]))
            ACT.append(int(a)); info, _, done = g.step(int(a))
            if done:
                break
        eps.append(dict(M1=np.array(M1, np.float32), px=np.array(PXK), pres=np.array(PRK), e=np.array(EK),
                        act=np.array(ACT), gtp=np.array(GTP), gtpr=np.array(GTPR), th=np.array(TH)))
    return eps


def selected_movers(px_row, pres_row, ec):
    """replicate perceived_state._build_one selection: present>0.5 non-effector channels, screen-y order, top-KG."""
    movers = sorted([c for c in range(len(px_row)) if c != ec and pres_row[c] > 0.5], key=lambda c: -px_row[c][1])
    return movers[:KG]


def main():
    eps = roll()
    # per-episode latched effector channel (agency, the deployed rule)
    eff_ok = eff_tot = 0
    opp_in_state = opp_present_frames = 0
    role_recall = {0: [0, 0], 1: [0, 0]}                    # role -> [in ANY detection, total]  (0=eff,1=opp)
    shell_recall = [0, 0]
    mover_pres, static_pres = [], []                        # D2a presence histogram
    mover_magno, static_magno, mover_chroma, static_chroma = [], [], [], []
    selected_is_static = 0; selected_tot = 0
    for e in eps:
        px, pres, act, gtp, gtpr, M1 = e["px"], e["pres"], e["act"], e["gtp"], e["gtpr"], e["M1"]
        ec = _effector_channel(px, act, len(PC.NR.ADAPT["combat"]["acts"]))
        for t in range(len(px)):
            gp, gpr = gtp[t], gtpr[t]
            # D1 effector correctness
            if gpr[0]:
                eff_tot += 1; eff_ok += np.hypot(*(px[t][ec] - gp[0])) < EFF_MATCH
            # D1 opponent-in-state + role recall (effector, opponent)
            sel = selected_movers(px[t], pres[t], ec)
            selpos = [px[t][c] for c in sel]
            for role, idx in (("eff", 0), ("opp", 1)):
                if gpr[idx]:
                    role_recall[idx][1] += 1
                    role_recall[idx][0] += any(np.hypot(*(px[t][c] - gp[idx])) < MATCH for c in range(len(px[t])) if pres[t][c] > 0.5)
            if gpr[1]:
                opp_present_frames += 1
                opp_in_state += any(np.hypot(*(sp - gp[1])) < MATCH for sp in selpos)
            # shells recall (roles 2..)
            for si in range(2, NS):
                if gpr[si]:
                    shell_recall[1] += 1
                    shell_recall[0] += any(np.hypot(*(px[t][c] - gp[si])) < MATCH for c in range(len(px[t])) if pres[t][c] > 0.5)
            # D2a presence + magno/chroma: classify each detection as mover (near a true opponent/shell) or static
            truemov = [gp[i] for i in range(1, NS) if gpr[i]]
            L, RG, BY, MG = M1[t][0], M1[t][1], M1[t][2], M1[t][3]
            for c in range(len(px[t])):
                x, y = int(np.clip(px[t][c][0], 0, 83)), int(np.clip(px[t][c][1], 0, 83))
                mg = float(MG[y, x]); ch = float(math.hypot(RG[y, x] - 0.5, BY[y, x] - 0.5))
                near_mov = any(np.hypot(*(px[t][c] - m)) < MATCH for m in truemov)
                near_any = near_mov or (gpr[0] and np.hypot(*(px[t][c] - gp[0])) < MATCH)
                if near_mov:
                    mover_pres.append(float(pres[t][c])); mover_magno.append(mg); mover_chroma.append(ch)
                elif not near_any:
                    static_pres.append(float(pres[t][c])); static_magno.append(mg); static_chroma.append(ch)
            # what gets selected: fraction of selected movers that are static (not near any true entity)
            for c in sel:
                selected_tot += 1
                near = (gpr[0] and np.hypot(*(px[t][c] - gp[0])) < MATCH) or any(np.hypot(*(px[t][c] - m)) < MATCH for m in truemov)
                selected_is_static += (not near)

    def pct(a, b): return 100 * a / max(b, 1)
    def ms(x): return (float(np.mean(x)), float(np.median(x)), len(x))
    L = ["# COMBAT PERCEIVED-STATE DIAGNOSTIC (D1 + D2a) — measured vs eval-only groundtruth", ""]
    L.append(f"## D1 — is the right thing in the state? ({len(eps)} eps)")
    L.append(f"- effector-channel correct (agency pick within {EFF_MATCH:.0f}px of true green tank): **{pct(eff_ok,eff_tot):.0f}%** ({eff_ok}/{eff_tot})")
    L.append(f"- OPPONENT in a selected mover slot (within {MATCH:.0f}px): **{pct(opp_in_state,opp_present_frames):.0f}%** ({opp_in_state}/{opp_present_frames})")
    L.append(f"- recall by role (in ANY present detection): effector {pct(*role_recall[0][::-1]):.0f}% · opponent {pct(*role_recall[1][::-1]):.0f}% · shells {pct(*shell_recall[::-1]):.0f}%")
    L.append(f"- of the KG selected 'movers', fraction that are STATIC (near no true entity): **{pct(selected_is_static,selected_tot):.0f}%** ({selected_is_static}/{selected_tot})")
    mp, sp = ms(mover_pres), ms(static_pres)
    mg, sg = ms(mover_magno), ms(static_magno); mc, sc = ms(mover_chroma), ms(static_chroma)
    L += ["", "## D2a — presence inversion + does motion/chroma separate movers from static field?",
          f"- proposer PRESENCE: true movers mean {mp[0]:.2f} (med {mp[1]:.2f}, n={mp[2]}) vs STATIC field mean {sp[0]:.2f} (med {sp[1]:.2f}, n={sp[2]})  → {'INVERTED' if mp[0] < sp[0] else 'ok'}",
          f"- MAGNO (motion) at detection: movers mean {mg[0]:.3f} vs static {sg[0]:.3f}  → {'separates ✓' if mg[0] > 1.5*sg[0]+1e-6 else 'does NOT separate'}",
          f"- CHROMA (|colour|) at detection: movers mean {mc[0]:.3f} vs static {sc[0]:.3f}  → {'separates ✓' if mc[0] > 1.5*sc[0]+1e-6 else 'does NOT separate'}"]
    rep = "\n".join(L); print("\n" + rep)
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "D1_D2_perception.md"), "w").write(rep + "\n")


if __name__ == "__main__":
    main()
