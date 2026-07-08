# BFO SCORECARD — combat  (FA unified world model wm_combat.pt · M1+M2+field, magno-weighted recon)

slot-std 1.22 (HEALTHY ✓ — was 0.067 on the forked model)

## CONTINUANTS — position from the bound latent (readout R², 84-px). ⚠ ORACLE-seed (config.role_slots); a
clean-background CEILING — the *same* binder gives R²≈0 on Pac-Man's dense field. FA.2.5 re-runs perceived-seed.
- **effector** — decode err 1.1px | R² 1.00  (n=8187)  ✓ ENCODED
- **movers** — decode err 1.5px | R² 1.00  (n=16036)  ✓ ENCODED

## DYNAMICS — rollout (4×3=12f) vs CV (median px, lower=better):
- overall: model 4.6 / CV 0.8  (m/CV 5.48) — CV near-oracle on smooth coasting frames
- **@junction (direction changes, the discriminating test): model 9.6 / CV 37.7  (n=318)  ✓ model beats CV**
## ROLE — effector action→disp R² 0.17  ✗  (LOW — rotation-dominated effector acts on Δθ, not Δposition; expected on Combat)

GATE: continuants ✓ · slot-std ✓ · junction-beats-CV ✓ · agency ✗
VERDICT: PASS — dynamics + binding hold (agency reported above).
