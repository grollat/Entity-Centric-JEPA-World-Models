# BFO SCORECARD — pacman  (FA unified world model wm_pacman.pt · M1+M2+field, magno-weighted recon)

slot-std 0.26 (HEALTHY — was 0.067 on the forked model)

## CONTINUANTS — position from the bound latent (readout R², 84-px). ⚠ ORACLE-seed (config.role_slots); a
clean-background CEILING — the *same* binder gives R²≈0 on Pac-Man's dense field. FA.2.5 re-runs perceived-seed.
- **effector** — decode err 5.7px | R² nan  (n=4370)  ✗ ENCODED
- **movers** — decode err 3.8px | R² 0.63  (n=47120)  ✓ ENCODED

## DYNAMICS — rollout (4×3=12f) vs CV (median px, lower=better):
- overall: model 21.3 / CV 29.7  (m/CV 0.72) — CV near-oracle on smooth coasting frames
- **@junction (direction changes, the discriminating test): model 18.6 / CV 35.9  (n=8016)  ✓ model beats CV**
## ROLE — effector action→disp R² 0.00  ✗  (LOW — effector agency is masked where the action often produces no Δposition: Combat rotates in place; Pac-Man is wall-blocked in the maze)

GATE: continuants ✗ · collapse ✓ (slot-std 0.26) · junction-beats-CV ✓ · agency ✗
VERDICT: RED — the pathological collapse or the dynamics gate failed — see above.
