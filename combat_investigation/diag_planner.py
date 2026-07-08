"""
D-planner — the player DOES NOTHING (grollat): a precision problem would move wrongly, inaction is a POLICY problem.
Measure the deployed perceived policy's ACTION distribution + the value spread (collapse?) + advantage signal.
Compare to the oracle-state policy. Non-invasive (uses the shared training as-is).
"""
import os, sys
for p in [".", "phase2", "phase4", "full_architecture"]:
    sys.path.insert(0, p)
sys.argv = ["x"]
import numpy as np, torch
import perceived_controller as PC
import nonreg_allgames as NR
from collections import Counter
from simulator import GAMES, Renderer
from softcolor import render_soft
from train_proposer import _chan
from perceived_state import PerceivedState

dev = PC.dev; A = NR.ADAPT["combat"]; NM = {0: "NOOP", 1: "FIRE", 2: "DOWN", 3: "UP", 4: "LEFT", 5: "RIGHT"}


@torch.no_grad()
def action_hist_perceived(pol, n=20, base=90000):
    acts = []
    for ep in range(n):
        g = GAMES["combat"](); g.reset(base + ep); ps = PerceivedState("combat", dev, len(A["acts"])); Lprev = None; pi = 0
        for t in range(1200):
            m1, Lprev = _chan(render_soft(g, Renderer), Lprev)
            st, _, _ = ps.step(m1, pi)
            pi = int(torch.argmax(pol(torch.from_numpy(st[None]).to(dev))[0]).item())
            acts.append(A["acts"][pi]); _, _, done = g.step(int(A["acts"][pi]))
            if done:
                break
    return acts


@torch.no_grad()
def action_hist_oracle(pol, n=20, base=90000):
    acts = []
    for ep in range(n):
        g = GAMES["combat"](); g.reset(base + ep); info = g.info()
        for t in range(1200):
            st, _, _ = NR.gstate(info)
            ai = int(torch.argmax(pol(torch.from_numpy(st[None]).to(dev))[0]).item())
            acts.append(A["acts"][ai]); info, _, done = g.step(int(A["acts"][ai]))
            if done:
                break
    return acts


def show(acts, tag):
    c = Counter(acts); tot = len(acts)
    mix = ", ".join(f"{NM[k]}:{100*v/tot:.0f}%" for k, v in sorted(c.items()))
    move = sum(v for k, v in c.items() if k in (2, 3, 4, 5))
    print(f"[{tag}] {tot} actions | mix {{{mix}}} | MOVES {100*move/tot:.0f}% of the time", flush=True)


print("=== training PERCEIVED combat policy ===", flush=True)
trp = PC.gen("combat", 48, 10000); Hp, Ht = NR.measure_hp("combat", trp)
mp, Hv = NR.train_value(trp, Hp, Ht, 0); polp = NR.train_policy(mp, trp, len(A["acts"]), Hv, 0)
# value spread on the perceived states (collapse check)
S = torch.tensor(np.concatenate([e["s"] for e in trp[:8]])).to(dev)
with torch.no_grad():
    _, V = mp(S)
print(f"perceived value std(V per channel) = {np.round(V.std(0).cpu().numpy(),3).tolist()}  (near 0 ⇒ collapsed value ⇒ flat policy)", flush=True)
show(action_hist_perceived(polp), "PERCEIVED policy deployed")

print("=== training ORACLE-state combat policy ===", flush=True)
tro = NR.gen("combat", 48, 10000); Hp2, Ht2 = NR.measure_hp("combat", tro)
mo, Hv2 = NR.train_value(tro, Hp2, Ht2, 0); polo = NR.train_policy(mo, tro, len(A["acts"]), Hv2, 0)
show(action_hist_oracle(polo), "ORACLE policy deployed")
print("PLANNER_DONE", flush=True)
