"""
STEP 3a+3b — reachability-gated recruitment + the three-controller comparison (oracle, n=60):
  flat AWR value-policy (baseline) · sub-goal AWR (STEP 1+2) · GOAL-ARBITRATION (new failsafe).
Decisive predictions: dense games INERT under arbitration (pong/breakout/SI = baseline); arbitration FUNCTIONAL
where AWR collapsed (Combat ≥ flat). Reports recruited-per-game + the three-controller table + non-reg.

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python subgoal_value/run_step3.py [seed]
"""
import os, sys
for p in [".", "phase2", "phase4", "full_architecture"]:
    sys.path.insert(0, p)
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
sys.argv = ["x"]
import numpy as np, torch
import nonreg_allgames as NR
import nested_value as NV
import arbitration as ARB
from simulator import GAMES

dev = NR.dev
GAMES4 = ["pong", "breakout", "combat", "space_invaders"]


@torch.no_grad()
def play(game, kind, seed, pol=None, arb=None):
    A = NR.ADAPT[game]; g = GAMES[game](); g.reset(seed); info = g.info()
    for t in range(A["maxstep"]):
        st, _, _ = NR.gstate(info)
        if kind == "arb":
            ai = arb.act(st, pol)[0]
        else:
            ai = int(torch.argmax(pol(torch.from_numpy(st[None]).float().to(dev))[0]))
        info, _, done = g.step(int(A["acts"][ai]))
        if done:
            break
    return bool(A["win"](g, info))


def sb(game, kind, pol=None, arb=None, n=60):
    return sum(play(game, kind, 90000 + SEED * 4000 + i, pol, arb) for i in range(n))


def main():
    rows = []
    for game in GAMES4:
        A = NR.ADAPT[game]; na = len(A["acts"])
        tr = NR.gen(game, 120, 10000 + SEED * 7000); Hp, Ht = NR.measure_hp(game, tr)
        m1, Hv1 = NR.train_value(tr, Hp, Ht, SEED); p1 = NR.train_policy(m1, tr, na, Hv1, SEED)
        w_flat = sb(game, "awr", pol=p1)
        # sub-goals: ALL discovered candidates (the reachability gate was broken/inverted; the arbitration failsafe —
        # AWR-for-reward-goal — is now what protects the dense games, independent of recruitment).
        P, sigma, chan, Hs = NV.discover(tr, Hp, Ht); nrec = len(P)
        fm = NV.train_forward(tr, na, SEED)
        # sub-goal AWR (STEP 1+2 controller, all protos, genuine PBRS) — expected to crash pong (the known failure)
        m2, Hv2, Hs2 = NV.train_nested(tr, P, sigma, chan, Hs, Hp, Ht, SEED, shaping=True, predictive=False, na=na)
        p2 = NV.train_policy_nested(m2, tr, na, Hv2, Hs2, SEED, wta=False, predictive=False)
        w_sub = sb(game, "awr", pol=p2)
        # 3b — arbitration controller: reward goal via the TRAINED AWR policy, descend to sub-goals only on stall
        eps = ARB._progress_eps(m1, fm, P, sigma, np.concatenate([e["s"] for e in tr[:20]]), na)
        arb = ARB.Arbitration(game, m1, fm, P, sigma, na, eps)
        w_arb = sb(game, "arb", pol=p1, arb=arb)
        rows.append((game, nrec, w_flat, w_sub, w_arb)); print(f"  {game}: flatAWR {w_flat}/60 · subAWR {w_sub}/60 · ARB {w_arb}/60 (eps {eps:.3f})", flush=True)

    L = ["# STEP 3 — reachability recruitment + goal-arbitration (oracle, n=60)", "",
         "| game | recruited | flat AWR | sub-goal AWR | GOAL-ARBITRATION |", "|---|---|---|---|---|"]
    for game, nr, wf, ws, wa in rows:
        L.append(f"| {game} | {nr} | {100*wf/60:.0f}% | {100*ws/60:.0f}% | **{100*wa/60:.0f}%** |")
    L += ["", "PASS iff arbitration is INERT on dense games (pong/breakout/SI ≈ flat AWR) AND FUNCTIONAL on Combat "
          "(≥ flat AWR, ideally ≥ sub-goal AWR). Arbitration acts by 1-step progress, not exponentiated advantage."]
    rep = "\n".join(L); print("\n" + rep)
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"STEP3_seed{SEED}.md"), "w").write(rep + "\n")


if __name__ == "__main__":
    main()
