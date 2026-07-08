"""
STEP 1 (invariance: pure potential shaping, NO WTA-as-policy-input) + STEP 2 (adaptive necessity-gated recruitment).
Per game: flat baseline vs adaptive-decomposed; report sub-goals RECRUITED per game (predict pong→0 inert, combat→few).
The decisive test: dense-reward games must recruit ≈0 and stay at their flat win% (inert); Combat keeps its lift.

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python subgoal_value/run_adaptive.py [seed]
"""
import os, sys
for p in [".", "phase2", "phase4", "full_architecture"]:
    sys.path.insert(0, p)
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
sys.argv = ["x"]
import numpy as np, torch
import nonreg_allgames as NR
import nested_value as NV
from simulator import GAMES

dev = NR.dev
GAMES4 = ["pong", "breakout", "combat", "space_invaders"]


@torch.no_grad()
def play(game, pol, seed):
    A = NR.ADAPT[game]; g = GAMES[game](); g.reset(seed); info = g.info(); rng = np.random.default_rng(seed ^ 7)
    for t in range(A["maxstep"]):
        st, _, _ = NR.gstate(info)
        ai = int(rng.integers(len(A["acts"]))) if pol is None else int(torch.argmax(pol(torch.from_numpy(st[None]).float().to(dev))[0]))
        info, _, done = g.step(int(A["acts"][ai]))
        if done:
            break
    return bool(A["win"](g, info))


def sb(game, pol, n=60, base=90000):
    return sum(play(game, pol, base + SEED * 4000 + i) for i in range(n))


def main():
    rows = []
    for game in GAMES4:
        A = NR.ADAPT[game]; na = len(A["acts"])
        tr = NR.gen(game, 120, 10000 + SEED * 7000); Hp, Ht = NR.measure_hp(game, tr)
        # rung 1 — flat
        m1, Hv1 = NR.train_value(tr, Hp, Ht, SEED); p1 = NR.train_policy(m1, tr, na, Hv1, SEED)
        S = torch.tensor(np.concatenate([e["s"] for e in tr[:12]])).to(dev)
        with torch.no_grad():
            std1 = float(m1(S)[1].std(0).mean())
        wf = sb(game, p1)
        # STEP 2 — discover candidates, then RECRUIT by necessity (value-gradient plateau via the forward model)
        Pc, sigma, chan, Hs = NV.discover(tr, Hp, Ht)
        keep, info = NV.recruit(tr, m1, Pc, sigma)
        nrec = info["recruited"]; print(f"    [{game}] corr(V,Φ) per proto: {info['corr']}", flush=True)
        if nrec == 0:                                            # inert by construction: no sub-goals → flat model
            wa, std2 = wf, std1; note = "INERT (0 recruited)"
        else:
            P, Hs2, chan2 = Pc[keep], Hs[keep], chan[keep]
            # STEP 1 invariance (corrected): PURE potential shaping only — NO non-invariant predictive credit, NO WTA
            # policy input. Potential-based shaping is policy-invariant, so recruiting must not be able to crash a game.
            m2, Hv2, Hs2 = NV.train_nested(tr, P, sigma, chan2, Hs2, Hp, Ht, SEED, shaping=True, predictive=False, na=na)
            p2 = NV.train_policy_nested(m2, tr, na, Hv2, Hs2, SEED, wta=False, predictive=False)
            std2 = NV.value_std(m2, tr); wa = sb(game, p2); note = f"{nrec} recruited"
        rows.append((game, len(Pc), nrec, wf, wa, std1, std2))
        print(f"[{game}] candidates {len(Pc)} → recruited {nrec} | flat {wf}/60 (std {std1:.3f}) → adaptive {wa}/60 (std {std2:.3f}) [{note}]", flush=True)

    L = ["# STEP 1+2 — adaptive (necessity-gated) sub-goal decomposition, 4 games (oracle, n=60)", "",
         "| game | candidate protos | RECRUITED | flat WIN% | adaptive WIN% | flat std → adaptive std |", "|---|---|---|---|---|---|"]
    for game, nc, nr, wf, wa, s1, s2 in rows:
        L.append(f"| {game} | {nc} | **{nr}** | {100*wf/60:.0f}% | {100*wa/60:.0f}% | {s1:.3f} → {s2:.3f} |")
    L += ["", "PASS iff dense-reward games (pong/breakout/SI) recruit ≈0 and stay at flat WIN% (INERT), while Combat "
          "recruits >0 and keeps its un-collapse. Adaptive DEPTH is data-driven (recruit only barren-progress regions)."]
    rep = "\n".join(L); print("\n" + rep)
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"STEP12_adaptive_seed{SEED}.md"), "w").write(rep + "\n")


if __name__ == "__main__":
    main()
