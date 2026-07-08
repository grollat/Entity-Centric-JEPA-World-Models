"""
D4 prototype (OFFLINE, non-invasive) — test candidate mover-cleaning gates BEFORE editing shared code.
Requirement: clean Combat's static junk WHILE keeping the opponent, AND be INERT on pong/SI (selection unchanged).
Candidate gate: a present mover is kept only if it is co-located with MAGNO motion energy (D2a: movers magno 0.12 vs
static 0.001, a 100x margin). Two constant-free variants tested + reported.
"""
from __future__ import annotations
import os, sys
import numpy as np
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, "phase0"), os.path.join(_ROOT, "phase1"), os.path.join(_ROOT, "phase2"),
           os.path.join(_ROOT, "phase4"), os.path.join(_ROOT, "full_architecture")):
    sys.path.insert(0, _p)
import config as C
import perception as P
import perceived_controller as PC
from perceived_state import _effector_channel, KG
from simulator import GAMES, Renderer
from softcolor import render_soft
from train_proposer import _chan

dev = PC.dev; MATCH = 8.0


def _magno_at(MG, px):
    x, y = int(np.clip(px[0], 0, 83)), int(np.clip(px[1], 0, 83)); return float(MG[y, x])


def current_movers(px_row, pres_row, ec):
    return sorted([c for c in range(len(px_row)) if c != ec and pres_row[c] > 0.5], key=lambda c: -px_row[c][1])[:KG]


def gated_movers(px_row, pres_row, ec, MG, mode):
    """candidate = present non-effector channels; keep only those with MAGNO above a data-driven motion floor."""
    cand = [c for c in range(len(px_row)) if c != ec and pres_row[c] > 0.5]
    mags = np.array([_magno_at(MG, px_row[c]) for c in cand])
    if len(cand) == 0:
        return []
    if mode == "framemean":
        floor = float(MG.mean())                                  # per-frame background motion level (measured)
    else:  # "gap": largest relative gap in the candidates' sorted magno; keep the high cluster if well-separated
        sm = np.sort(mags)[::-1]
        if len(sm) < 2:
            floor = -1.0
        else:
            gaps = sm[:-1] - sm[1:]; gi = int(np.argmax(gaps))
            floor = (sm[gi] + sm[gi + 1]) / 2 if gaps[gi] > 2 * (sm[gi + 1] + 1e-6) else -1.0  # split only if clearly bimodal
    keep = [c for c, m in zip(cand, mags) if m > floor]
    return sorted(keep, key=lambda c: -px_row[c][1])[:KG]


def roll(game, n_eps, base):
    A = PC.NR.ADAPT.get(game); eps = []
    for ep in range(n_eps):
        g = GAMES[game](); g.reset(base + ep); rng = np.random.default_rng(base + ep); info = g.info()
        PXK, PRK, MGK, ACT, GTP, GTPR = [], [], [], [], [], []; Lprev = None
        acts = A["acts"] if A else C.ACTIONS[game]; a2i = {a: i for i, a in enumerate(acts)}
        for t in range(400):
            m1, Lprev = _chan(render_soft(g, Renderer), Lprev)
            kp, pres, _ = P.detect(game, m1, dev); px = (kp + 1) / 2 * 84
            posn, gpr = C.role_slots(info, C.NS[game], game); gp = np.stack([(posn[:, 0] + 1) / 2 * 84, (posn[:, 1] + 1) / 2 * 84], -1)
            PXK.append(px); PRK.append(pres); MGK.append(m1[3]); GTP.append(gp); GTPR.append(gpr)
            a = int(rng.choice(acts)); ACT.append(a2i[a]); info, _, done = g.step(a)
            if done:
                break
        eps.append(dict(px=np.array(PXK), pres=np.array(PRK), mg=np.array(MGK), act=np.array(ACT),
                        gtp=np.array(GTP), gtpr=np.array(GTPR)))
    return eps


def evaluate(game, n_eps, base, opp_role=None):
    eps = roll(game, n_eps, base); acts = PC.NR.ADAPT.get(game, {}).get("acts", C.ACTIONS[game])
    out = {}
    for mode in ("current", "framemean", "gap"):
        opp_ok = opp_tot = junk = seltot = changed = selframes = 0
        for e in eps:
            px, pres, mg, act, gtp, gtpr = e["px"], e["pres"], e["mg"], e["act"], e["gtp"], e["gtpr"]
            ec = _effector_channel(px, act, len(acts))
            for t in range(len(px)):
                cur = current_movers(px[t], pres[t], ec)
                sel = cur if mode == "current" else gated_movers(px[t], pres[t], ec, mg[t], mode)
                if mode != "current":
                    changed += (set(sel) != set(cur)); selframes += 1
                gp, gpr = gtp[t], gtpr[t]
                truemov = [gp[i] for i in range(1, C.NS[game]) if gpr[i]]
                if opp_role is not None and gpr[opp_role]:
                    opp_tot += 1; opp_ok += any(np.hypot(*(px[t][c] - gp[opp_role]) ) < MATCH for c in sel)
                for c in sel:
                    seltot += 1
                    near = (gpr[0] and np.hypot(*(px[t][c] - gp[0])) < MATCH) or any(np.hypot(*(px[t][c] - m)) < MATCH for m in truemov)
                    junk += (not near)
        out[mode] = dict(opp=100 * opp_ok / max(opp_tot, 1), junk=100 * junk / max(seltot, 1),
                         changed=100 * changed / max(selframes, 1))
    return out


def main():
    L = ["# D4 PROTOTYPE (offline) — magno-gated mover selection: clean Combat, inert elsewhere?", ""]
    combat = evaluate("combat", 8, 6000, opp_role=1)
    L.append("## Combat (opponent-retention should stay ~100%, junk should DROP):")
    for mode in ("current", "framemean", "gap"):
        c = combat[mode]; L.append(f"- {mode:9s}: opponent-in-state {c['opp']:.0f}% · static junk {c['junk']:.0f}% · selection changed {c['changed']:.0f}%")
    for game in ("pong", "space_invaders"):
        r = evaluate(game, 6, 8000)
        L.append(f"## {game} (INERTNESS — 'changed' must be ~0%):")
        for mode in ("framemean", "gap"):
            L.append(f"- {mode:9s}: selection changed {r[mode]['changed']:.0f}% · junk {r[mode]['junk']:.0f}%")
    rep = "\n".join(L); print("\n" + rep)
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "D4_prototype.md"), "w").write(rep + "\n")


if __name__ == "__main__":
    main()
