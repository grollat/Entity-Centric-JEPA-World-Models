# BFO SCORECARD — breakout  (FA unified world model wm_breakout.pt · M1+M2+field, magno-weighted recon)

slot-std 0.34 (HEALTHY — was 0.067 on the forked model)

## CONTINUANTS — position from the bound latent (readout R², 84-px). ⚠ ORACLE-seed (config.role_slots); a
clean-background CEILING — the *same* binder gives R²≈0 on Pac-Man's dense field. FA.2.5 re-runs perceived-seed.
- **effector** — decode err 0.1px | R² nan  (n=14216)  ✗ ENCODED
- **movers** — decode err 0.0px | R² nan  (n=153999)  ✗ ENCODED

## DYNAMICS — rollout (4×3=12f) vs CV (median px, lower=better):
- overall: model 25.6 / CV 25.2  (m/CV 1.02) — CV near-oracle on smooth coasting frames
- **@junction (direction changes, the discriminating test): model 32.1 / CV 42.7  (n=15717)  ✓ model beats CV**
## ROLE — effector action→disp R² 0.01  ✗  (LOW — effector agency is masked where the action often produces no Δposition: Combat rotates in place; Pac-Man is wall-blocked in the maze)

GATE: continuants ✗ · collapse ✓ (slot-std 0.34) · junction-beats-CV ✓ · agency ✗
VERDICT: RED — the pathological collapse or the dynamics gate failed — see above.
