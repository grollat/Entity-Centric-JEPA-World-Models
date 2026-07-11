# BFO SCORECARD — pong  (FA unified world model wm_pong.pt · M1+M2+field, magno-weighted recon)

slot-std 0.45 (HEALTHY — was 0.067 on the forked model)

## CONTINUANTS — position from the bound latent (readout R², 84-px). ⚠ ORACLE-seed (config.role_slots); a
clean-background CEILING — the *same* binder gives R²≈0 on Pac-Man's dense field. FA.2.5 re-runs perceived-seed.
- **effector** — decode err 1.4px | R² nan  (n=14304)  ✗ ENCODED
- **movers** — decode err 2.3px | R² 0.94  (n=41315)  ✓ ENCODED

## DYNAMICS — rollout (4×3=12f) vs CV (median px, lower=better):
- overall: model 30.5 / CV 9.4  (m/CV 3.25) — CV near-oracle on smooth coasting frames
- **@junction (direction changes, the discriminating test): model 22.7 / CV 15.1  (n=3188)  ✗ model beats CV**
## ROLE — effector action→disp R² 0.11  ✗  (LOW — effector agency is masked where the action often produces no Δposition: Combat rotates in place; Pac-Man is wall-blocked in the maze)

GATE: continuants ✗ · collapse ✓ (slot-std 0.45) · junction-beats-CV ✗ · agency ✗
VERDICT: RED — the pathological collapse or the dynamics gate failed — see above.
