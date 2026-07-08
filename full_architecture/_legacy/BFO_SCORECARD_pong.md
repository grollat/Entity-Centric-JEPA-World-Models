# BFO SCORECARD — pong  (FA unified world model wm_pong.pt · M1+M2+field, magno-weighted recon)

slot-std 0.57 (HEALTHY — was 0.067 on the forked model)

## CONTINUANTS — position from the bound latent (readout R², 84-px). ⚠ ORACLE-seed (config.role_slots); a
clean-background CEILING — the *same* binder gives R²≈0 on Pac-Man's dense field. FA.2.5 re-runs perceived-seed.
- **effector** — decode err 0.9px | R² nan  (n=14304)  ✗ ENCODED
- **movers** — decode err 3.1px | R² 0.93  (n=28437)  ✓ ENCODED

## DYNAMICS — rollout (4×3=12f) vs CV (median px, lower=better):
- overall: model 21.5 / CV 15.1  (m/CV 1.42) — CV near-oracle on smooth coasting frames
- **@junction (direction changes, the discriminating test): model 27.5 / CV 63.0  (n=3221)  ✓ model beats CV**
## ROLE — effector action→disp R² 0.18  ✗  (LOW — effector agency is masked where the action often produces no Δposition: Combat rotates in place; Pac-Man is wall-blocked in the maze)

GATE: continuants ✗ · collapse ✓ (slot-std 0.57) · junction-beats-CV ✓ · agency ✗
VERDICT: RED — the pathological collapse or the dynamics gate failed — see above.
