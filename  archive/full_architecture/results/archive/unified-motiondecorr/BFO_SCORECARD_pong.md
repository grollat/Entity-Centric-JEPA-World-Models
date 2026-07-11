# BFO SCORECARD — pong  (FA unified world model wm_pong.pt · M1+M2+field, magno-weighted recon)

slot-std 0.34 (HEALTHY — was 0.067 on the forked model)

## CONTINUANTS — position from the bound latent (readout R², 84-px). ⚠ ORACLE-seed (config.role_slots); a
clean-background CEILING — the *same* binder gives R²≈0 on Pac-Man's dense field. FA.2.5 re-runs perceived-seed.
- **effector** — decode err 0.8px | R² nan  (n=14304)  ✗ ENCODED
- **movers** — decode err 2.8px | R² 0.94  (n=146739)  ✓ ENCODED

## DYNAMICS — rollout (4×3=12f) vs CV (median px, lower=better):
- overall: model 33.7 / CV 29.4  (m/CV 1.15) — CV near-oracle on smooth coasting frames
- **@junction (direction changes, the discriminating test): model 33.2 / CV 88.9  (n=13891)  ✓ model beats CV**
## ROLE — effector action→disp R² 0.19  ✗  (LOW — effector agency is masked where the action often produces no Δposition: Combat rotates in place; Pac-Man is wall-blocked in the maze)

GATE: continuants ✗ · collapse ✓ (slot-std 0.34) · junction-beats-CV ✓ · agency ✗
VERDICT: RED — the pathological collapse or the dynamics gate failed — see above.
