# BFO SCORECARD — pong  (FA unified world model wm_pong.pt · M1+M2+field, magno-weighted recon)

slot-std 0.21 (HEALTHY — was 0.067 on the forked model)

## CONTINUANTS — position from the bound latent (readout R², 84-px). ⚠ ORACLE-seed (config.role_slots); a
clean-background CEILING — the *same* binder gives R²≈0 on Pac-Man's dense field. FA.2.5 re-runs perceived-seed.
- **effector** — decode err 1.0px | R² nan  (n=14304)  ✗ ENCODED
- **movers** — decode err 2.1px | R² 0.96  (n=58140)  ✓ ENCODED

## DYNAMICS — rollout (4×3=12f) vs CV (median px, lower=better):
- overall: model 22.1 / CV 8.4  (m/CV 2.63) — CV near-oracle on smooth coasting frames
- **@junction (direction changes, the discriminating test): model 30.5 / CV 13.3  (n=2479)  ✗ model beats CV**
## ROLE — effector action→disp R² 0.09  ✗  (LOW — effector agency is masked where the action often produces no Δposition: Combat rotates in place; Pac-Man is wall-blocked in the maze)

GATE: continuants ✗ · collapse ✓ (slot-std 0.21) · junction-beats-CV ✗ · agency ✗
VERDICT: RED — the pathological collapse or the dynamics gate failed — see above.
