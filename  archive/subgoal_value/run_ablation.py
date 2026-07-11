"""
A3 — THE DECOMPOSITION TEST. Ablation ladder on ORACLE Combat (isolates the value from the perception wall):
  1. flat multi-channel (today)               — baseline (~62% / std≈0.01)
  2. + sub-goal potential shaping (dense credit)
  4. + WTA-selector-conditioned policy (full artificial-BG)
Report win% + value std for each. (Rung 3, model-based predictive credit, is added in a second pass if 2 shows signal.)

    PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python subgoal_value/run_ablation.py [game]
"""
import os, sys
for p in [".", "phase2", "phase4", "full_architecture"]:
    sys.path.insert(0, p)
game = sys.argv[1] if len(sys.argv) > 1 else "combat"
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0
sys.argv = ["x"]
import numpy as np, torch
import nonreg_allgames as NR
import nested_value as NV
from simulator import GAMES

dev = NR.dev


@torch.no_grad()
def play(game, pol, m, seed, wta=False):
    A = NR.ADAPT[game]; g = GAMES[game](); g.reset(seed); info = g.info(); rng = np.random.default_rng(seed ^ 7)
    for t in range(A["maxstep"]):
        st, _, _ = NR.gstate(info)
        if pol is None:                                          # random baseline
            ai = int(rng.integers(len(A["acts"])))
        else:
            x = st
            if wta and m is not None and getattr(m, "M", 0):
                _, _, Vs = m(torch.from_numpy(st[None]).float().to(dev)); w = int(Vs.argmax())
                x = np.concatenate([st, np.eye(m.M, dtype=np.float32)[w]])
            ai = int(torch.argmax(pol(torch.from_numpy(x[None]).float().to(dev))[0]))
        info, _, done = g.step(int(A["acts"][ai]))
        if done:
            break
    return bool(A["win"](g, info))


def scoreboard(game, pol, m, wta, n=40, base=90000):
    win = sum(play(game, pol, m, base + i, wta) for i in range(n)); rand = sum(play(game, None, m, base + i, False) for i in range(n))
    return win, n, rand


def main():
    A = NR.ADAPT[game]; na = len(A["acts"]); NSC = 60
    tr = NR.gen(game, 120, 10000 + SEED * 7000); Hp, Ht = NR.measure_hp(game, tr)
    print(f"[{game}] {len(tr)} eps · Hp={Hp} Ht={Ht}", flush=True)
    rows = []

    # rung 1 — flat
    m1, Hv1 = NR.train_value(tr, Hp, Ht, SEED); p1 = NR.train_policy(m1, tr, na, Hv1, SEED)
    S = torch.tensor(np.concatenate([e["s"] for e in tr[:12]])).to(dev)
    with torch.no_grad():
        std1 = float(m1(S)[1].std(0).mean())
    w1, n1, r1 = scoreboard(game, p1, None, False, n=NSC, base=90000 + SEED * 4000)
    rows.append(("1. flat multi-channel", w1, n1, r1, std1)); print(f"  rung1 flat: {w1}/{n1} std {std1:.3f}", flush=True)

    # discover sub-goals (once)
    P, sigma, chan, Hs = NV.discover(tr, Hp, Ht)
    print(f"  discovered {len(P)} sub-goal prototypes · σ={sigma:.2f}", flush=True)

    # rung 2 — + potential shaping
    m2, Hv2, Hs2 = NV.train_nested(tr, P, sigma, chan, Hs, Hp, Ht, SEED, shaping=True)
    p2 = NV.train_policy_nested(m2, tr, na, Hv2, Hs2, SEED, wta=False)
    std2 = NV.value_std(m2, tr); w2, n2, r2 = scoreboard(game, p2, m2, False, n=NSC, base=90000 + SEED * 4000)
    rows.append(("2. + subgoal shaping", w2, n2, r2, std2)); print(f"  rung2 shaping: {w2}/{n2} std {std2:.3f}", flush=True)

    # rung 3 — + model-based predictive credit (the non-monotonic enabler)
    fm = NV.train_forward(tr, na, SEED)
    m3, Hv3, Hs3 = NV.train_nested(tr, P, sigma, chan, Hs, Hp, Ht, SEED, shaping=True, predictive=True, fm=fm, na=na)
    p3 = NV.train_policy_nested(m3, tr, na, Hv3, Hs3, SEED, wta=False, predictive=True, fm=fm)
    std3 = NV.value_std(m3, tr); w3, n3, r3 = scoreboard(game, p3, m3, False, n=NSC, base=90000 + SEED * 4000)
    rows.append(("3. + predictive credit", w3, n3, r3, std3)); print(f"  rung3 predictive: {w3}/{n3} std {std3:.3f}", flush=True)

    # rung 4 — + WTA-conditioned policy (on the predictive value)
    p4 = NV.train_policy_nested(m3, tr, na, Hv3, Hs3, SEED, wta=True, predictive=True, fm=fm)
    w4, n4, r4 = scoreboard(game, p4, m3, True, n=NSC, base=90000 + SEED * 4000)
    rows.append(("4. + WTA-selector policy", w4, n4, r4, std3)); print(f"  rung4 WTA: {w4}/{n4}", flush=True)

    L = [f"# A3 — DECOMPOSITION ABLATION ({game}, oracle state)", "",
         "| rung | WIN% (n) | vs random | value std(V) |", "|---|---|---|---|"]
    for name, w, n, r, std in rows:
        L.append(f"| {name} | **{100*w/n:.0f}%** ({w}/{n}) | {100*r/n:.0f}% | {std:.3f} |")
    L += ["", f"Baseline flat = {100*rows[0][1]/rows[0][2]:.0f}% / std {rows[0][4]:.3f}. Decomposition helps iff a lower rung "
          "lifts WIN% AND un-collapses std(V) ≫ 0.01. (Rung 3 predictive credit pending if rung 2 shows signal.)"]
    print("SEEDROW " + game + " seed=%d " % SEED + " ".join("%s=%d/%d" % (nm.split(".")[0], w, n) for nm,w,n,r,std in rows) + " std=%.3f,%.3f" % (rows[0][4], rows[1][4]))
    rep = "\n".join(L); print("\n" + rep)
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"A3_ablation_{game}.md"), "w").write(rep + "\n")


if __name__ == "__main__":
    main()
