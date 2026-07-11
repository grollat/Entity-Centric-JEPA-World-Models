# BFO SCORECARD — combat  (FA unified world model wm_combat.pt · M1+M2+field, magno-weighted recon)

slot-std 0.22 (HEALTHY — was 0.067 on the forked model)

## CONTINUANTS — position from the bound latent (readout R², 84-px). ⚠ ORACLE-seed (config.role_slots); a
clean-background CEILING — the *same* binder gives R²≈0 on Pac-Man's dense field. FA.2.5 re-runs perceived-seed.
- **effector** — decode err 26.0px | R² 0.07  (n=9734)  ✗ ENCODED
- **movers** — decode err 22.7px | R² -0.10  (n=38134)  ✗ ENCODED

## DYNAMICS — rollout (4×3=12f) vs CV (median px, lower=better):
- overall: model 36.6 / CV 8.4  (m/CV 4.36) — CV near-oracle on smooth coasting frames
- **@junction (direction changes, the discriminating test): model 34.0 / CV 21.4  (n=2544)  ✗ model beats CV**
## ROLE — effector action→disp R² 0.00  ✗  (LOW — effector agency is masked where the action often produces no Δposition: Combat rotates in place; Pac-Man is wall-blocked in the maze)

GATE: continuants ✗ · collapse ✓ (slot-std 0.22) · junction-beats-CV ✗ · agency ✗
VERDICT: RED — the pathological collapse or the dynamics gate failed — see above.
