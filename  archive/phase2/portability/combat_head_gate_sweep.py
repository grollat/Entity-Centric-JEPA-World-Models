"""Sweep the combiner onset-override gate_ratio on the saved build-7 head, to pick a deploy threshold that keeps
the onset win while recovering CV's aggregate. Reuses eval_band from combat_orientation_head (no retrain).
    python -m portability.combat_head_gate_sweep"""
from __future__ import annotations
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PHASE1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "phase1")
sys.path.insert(0, _PHASE1)
import portability.combat_orientation_head as H

bands = [6000, 8000, 10000, 12000]
m = H._model_head(H.dev); m.load_state_dict(torch.load(H.CKPT, map_location=H.dev)["model"]); m.eval()
print("gate  | band  ONSET head/CV/COMB | ALL head/CV/COMB | verdict")
for gr in [2.0, 2.5, 3.0, 4.0]:
    nwin = 0; rows = []
    for tb in bands:
        r = H.eval_band(m, tb, gate_ratio=gr)
        win_on = r["k_on"] > r["c_on"]; win_all = r["k_all"] >= r["c_all"] - 0.03
        nwin += int(win_on and win_all)
        rows.append((tb, r))
    for tb, r in rows:
        print(f"  {gr:>3} | {tb:>5}  {r['m_on']:+.2f}/{r['c_on']:+.2f}/{r['k_on']:+.2f}     {r['m_all']:+.2f}/{r['c_all']:+.2f}/{r['k_all']:+.2f}")
    print(f"  ---> gate_ratio={gr}: combiner BEATS CV both on {nwin}/4 bands\n", flush=True)
