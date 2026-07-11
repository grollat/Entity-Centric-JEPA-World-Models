# BFO SCORECARD — breakout  (FA unified world model wm_breakout.pt · M1+M2+field, magno-weighted recon)

slot-std 0.24 (HEALTHY — was 0.067 on the forked model)

## CONTINUANTS — position from the bound latent (readout R², 84-px). ⚠ ORACLE-seed (config.role_slots); a
clean-background CEILING — the *same* binder gives R²≈0 on Pac-Man's dense field. FA.2.5 re-runs perceived-seed.
- **effector** — decode err 0.0px | R² nan  (n=14216)  ✗ ENCODED
- **movers** — decode err 0.0px | R² nan  (n=73497)  ✗ ENCODED

## DYNAMICS — rollout (4×3=12f) vs CV (median px, lower=better):
- overall: model 25.5 / CV 11.9  (m/CV 2.15) — CV near-oracle on smooth coasting frames
- **@junction (direction changes, the discriminating test): model 38.5 / CV 15.1  (n=7779)  ✗ model beats CV**
## ROLE — effector action→disp R² 0.01  ✗  (LOW — effector agency is masked where the action often produces no Δposition: Combat rotates in place; Pac-Man is wall-blocked in the maze)

GATE: continuants ✗ · collapse ✓ (slot-std 0.24) · junction-beats-CV ✗ · agency ✗
VERDICT: RED — the pathological collapse or the dynamics gate failed — see above.
