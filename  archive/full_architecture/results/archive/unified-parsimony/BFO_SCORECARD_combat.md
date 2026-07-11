# BFO SCORECARD — combat  (FA unified world model wm_combat.pt · M1+M2+field, magno-weighted recon)

slot-std 0.22 (HEALTHY — was 0.067 on the forked model)

## CONTINUANTS — position from the bound latent (readout R², 84-px). ⚠ ORACLE-seed (config.role_slots); a
clean-background CEILING — the *same* binder gives R²≈0 on Pac-Man's dense field. FA.2.5 re-runs perceived-seed.
- **effector** — decode err 25.7px | R² 0.12  (n=9734)  ✗ ENCODED
- **movers** — decode err 23.0px | R² -0.09  (n=47629)  ✗ ENCODED

## DYNAMICS — rollout (4×3=12f) vs CV (median px, lower=better):
- overall: model 44.1 / CV 9.4  (m/CV 4.69) — CV near-oracle on smooth coasting frames
- **@junction (direction changes, the discriminating test): model 40.3 / CV 22.6  (n=3373)  ✗ model beats CV**
## ROLE — effector action→disp R² 0.00  ✗  (LOW — effector agency is masked where the action often produces no Δposition: Combat rotates in place; Pac-Man is wall-blocked in the maze)

GATE: continuants ✗ · collapse ✓ (slot-std 0.22) · junction-beats-CV ✗ · agency ✗
VERDICT: RED — the pathological collapse or the dynamics gate failed — see above.
