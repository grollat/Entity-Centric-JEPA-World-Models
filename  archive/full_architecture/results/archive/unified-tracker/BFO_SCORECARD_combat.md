# BFO SCORECARD — combat  (FA unified world model wm_combat.pt · M1+M2+field, magno-weighted recon)

slot-std 0.76 (HEALTHY — was 0.067 on the forked model)

## CONTINUANTS — position from the bound latent (readout R², 84-px). ⚠ ORACLE-seed (config.role_slots); a
clean-background CEILING — the *same* binder gives R²≈0 on Pac-Man's dense field. FA.2.5 re-runs perceived-seed.
- **effector** — decode err 23.6px | R² 0.05  (n=9734)  ✗ ENCODED
- **movers** — decode err 21.0px | R² -0.15  (n=45093)  ✗ ENCODED

## DYNAMICS — rollout (4×3=12f) vs CV (median px, lower=better):
- overall: model 41.5 / CV 5.8  (m/CV 7.11) — CV near-oracle on smooth coasting frames
- **@junction (direction changes, the discriminating test): model 34.8 / CV 24.5  (n=2988)  ✗ model beats CV**
## ROLE — effector action→disp R² 0.00  ✗  (LOW — effector agency is masked where the action often produces no Δposition: Combat rotates in place; Pac-Man is wall-blocked in the maze)

GATE: continuants ✗ · collapse ✓ (slot-std 0.76) · junction-beats-CV ✗ · agency ✗
VERDICT: RED — the pathological collapse or the dynamics gate failed — see above.
