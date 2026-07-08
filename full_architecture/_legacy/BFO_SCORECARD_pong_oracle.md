# BFO SCORECARD — pong  (FA unified world model wm_pong.pt · M1+M2+field, magno-weighted recon)

slot-std 0.24 (HEALTHY ✓ — was 0.067 on the forked model)

## CONTINUANTS — position from the bound latent (readout R², 84-px). ⚠ ORACLE-seed (config.role_slots); a
clean-background CEILING — the *same* binder gives R²≈0 on Pac-Man's dense field. FA.2.5 re-runs perceived-seed.
- **effector** — decode err 2.6px | R² 0.99  (n=14304)  ✓ ENCODED
- **movers** — decode err 3.0px | R² 0.99  (n=28608)  ✓ ENCODED

## DYNAMICS — rollout (4×3=12f) vs CV (median px, lower=better):
- overall: model 3.4 / CV 0.0  (m/CV 141200.60) — CV near-oracle on smooth coasting frames
- **@junction (direction changes, the discriminating test): model 3.9 / CV 17.4  (n=203)  ✓ model beats CV**
## ROLE — effector action→disp R² 0.95  ✓

GATE: continuants ✓ · slot-std ✓ · junction-beats-CV ✓ · agency ✓
VERDICT: PASS — dynamics + binding hold (agency reported above).
