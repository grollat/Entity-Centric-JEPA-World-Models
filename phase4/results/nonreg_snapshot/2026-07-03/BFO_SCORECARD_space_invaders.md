# BFO SCORECARD — space_invaders  (FA unified world model wm_space_invaders.pt · M1+M2+field, magno-weighted recon)

slot-std 1.14 (HEALTHY ✓ — was 0.067 on the forked model)

## CONTINUANTS — position from the bound latent (readout R², 84-px). ⚠ ORACLE-seed (config.role_slots); a
clean-background CEILING — the *same* binder gives R²≈0 on Pac-Man's dense field. FA.2.5 re-runs perceived-seed.
- **effector** — decode err 0.9px | R² 1.00  (n=14304)  ✓ ENCODED
- **movers** — decode err 0.9px | R² 1.00  (n=22179)  ✓ ENCODED

## DYNAMICS — rollout (4×3=12f) vs CV (median px, lower=better):
- overall: model 4.8 / CV 5.0  (m/CV 0.95) — CV near-oracle on smooth coasting frames
- **@junction (direction changes, the discriminating test): model 21.0 / CV 60.1  (n=1322)  ✓ model beats CV**
## ROLE — effector action→disp R² 0.99  ✓

GATE: continuants ✓ · slot-std ✓ · junction-beats-CV ✓ · agency ✓
VERDICT: PASS — dynamics + binding hold (agency reported above).
