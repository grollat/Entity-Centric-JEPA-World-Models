"""D0 — the oracle-state ceiling: run the ORACLE-state controller (nonreg_allgames value+AWR on gstate) on Combat
with the current teacher vs an approach-augmented teacher. Confirms perception is the wall and sizes the target."""
import os, sys
for p in [".", "phase2", "phase4", "full_architecture"]:
    sys.path.insert(0, p)
import nonreg_allgames as NR
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diag_agency_teacher import approach_heur

orig = NR.ADAPT["combat"]["heur"]
print("=== D0 oracle-state controller, Combat ===", flush=True)
r1 = NR.run_game("combat")
print(f"  [current teacher]  oracle-state WIN {r1['win']}/{r1['win']+r1['loss']} = {100*r1['win']/(r1['win']+r1['loss']):.0f}% vs random {100*r1['rand']/(r1['win']+r1['loss']):.0f}%", flush=True)
NR.ADAPT["combat"]["heur"] = approach_heur
r2 = NR.run_game("combat")
print(f"  [approach teacher] oracle-state WIN {r2['win']}/{r2['win']+r2['loss']} = {100*r2['win']/(r2['win']+r2['loss']):.0f}% vs random {100*r2['rand']/(r2['win']+r2['loss']):.0f}%", flush=True)
NR.ADAPT["combat"]["heur"] = orig
print("D0_DONE", flush=True)
