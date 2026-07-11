# BFO SCORECARD — combat  (FA unified world model wm_combat.pt · M1+M2+field, magno-weighted recon)

slot-std 0.54 (HEALTHY — was 0.067 on the forked model)

## CONTINUANTS — position from the bound latent (readout R², 84-px). ⚠ ORACLE-seed (config.role_slots); a
clean-background CEILING — the *same* binder gives R²≈0 on Pac-Man's dense field. FA.2.5 re-runs perceived-seed.
- **effector** — decode err 22.8px | R² 0.12  (n=9734)  ✗ ENCODED
- **movers** — decode err 21.7px | R² -0.21  (n=38083)  ✗ ENCODED

## DYNAMICS — rollout (4×3=12f) vs CV (median px, lower=better):
- overall: model 43.5 / CV 4.2  (m/CV 10.36) — CV near-oracle on smooth coasting frames
- **@junction (direction changes, the discriminating test): model 38.5 / CV 21.0  (n=2030)  ✗ model beats CV**
## ROLE — effector action→disp R² 0.00  ✗  (LOW — effector agency is masked where the action often produces no Δposition: Combat rotates in place; Pac-Man is wall-blocked in the maze)

GATE: continuants ✗ · collapse ✓ (slot-std 0.54) · junction-beats-CV ✗ · agency ✗
VERDICT: RED — the pathological collapse or the dynamics gate failed — see above.
