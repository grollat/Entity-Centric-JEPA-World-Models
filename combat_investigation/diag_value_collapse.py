"""Why does the perceived Combat value collapse (std≈0.01 → flat policy → inaction)? Test the data-quantity lever:
combat gives ONE terminal win/loss per episode (~48 labels at 48 eps). Does more data un-collapse the value?
Report std(V) + deployed win% + action-entropy at 48 vs 200 episodes (current teacher, no other change)."""
import os, sys
for p in [".", "phase2", "phase4", "full_architecture"]:
    sys.path.insert(0, p)
sys.argv = ["x"]
import numpy as np, torch
import perceived_controller as PC
import nonreg_allgames as NR

A = NR.ADAPT["combat"]; dev = PC.dev


def run(n_eps):
    tr = PC.gen("combat", n_eps, 10000); Hp, Ht = NR.measure_hp("combat", tr)
    npos = int(sum((e["r"] > 0).any() for e in tr)); nneg = int(sum((e["r"] < 0).any() for e in tr))
    m, Hv = NR.train_value(tr, Hp, Ht, 0); pol = NR.train_policy(m, tr, len(A["acts"]), Hv, 0)
    S = torch.tensor(np.concatenate([e["s"] for e in tr[:min(len(tr),12)]])).to(dev)
    with torch.no_grad():
        vstd = float((m(S)[1]).std(0).mean().cpu())
    win = sum(PC.play("combat", pol, 90000 + i) for i in range(24)); rand = sum(PC.play("combat", None, 90000 + i) for i in range(24))
    return dict(n=n_eps, pos=npos, neg=nneg, vstd=vstd, win=win, rand=rand)


for ne in (48, 200):
    r = run(ne)
    print(f"[{r['n']} eps | {r['pos']} wins + {r['neg']} losses = {r['pos']+r['neg']} labels] "
          f"value std {r['vstd']:.3f} | perceived WIN {r['win']}/24={100*r['win']/24:.0f}% vs random {100*r['rand']/24:.0f}%", flush=True)
print("VALUE_DATA_DONE", flush=True)
