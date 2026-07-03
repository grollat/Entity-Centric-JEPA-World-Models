# BFO SCORECARD — breakout  (FA unified world model wm_breakout.pt · M1+M2+field, magno-weighted recon)

slot-std 1.94 (HEALTHY ✓ — was 0.067 on the forked model)

## CONTINUANTS — position from the bound latent (readout R², 84-px). ⚠ ORACLE-seed (config.role_slots); a
clean-background CEILING — the *same* binder gives R²≈0 on Pac-Man's dense field. FA.2.5 re-runs perceived-seed.
- **effector** — decode err 0.5px | R² 1.00  (n=14304)  ✓ ENCODED
- **movers** — decode err 1.2px | R² 1.00  (n=14304)  ✓ ENCODED

## DYNAMICS — rollout (4×3=12f) vs CV (median px, lower=better):
- overall: model 3.6 / CV 3.4  (m/CV 1.07) — CV near-oracle on smooth coasting frames
- **@junction (direction changes, the discriminating test): model 4.7 / CV 13.7  (n=900)  ✓ model beats CV**
## ROLE — effector action→disp R² 0.94  ✓

GATE: continuants ✓ · slot-std ✓ · junction-beats-CV ✓ · agency ✓
VERDICT: PASS — dynamics + binding hold (agency reported above).
