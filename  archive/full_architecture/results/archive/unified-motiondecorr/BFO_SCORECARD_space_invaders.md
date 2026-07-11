# BFO SCORECARD — space_invaders  (FA unified world model wm_space_invaders.pt · M1+M2+field, magno-weighted recon)

slot-std 0.13 (COLLAPSED — was 0.067 on the forked model)

## CONTINUANTS — position from the bound latent (readout R², 84-px). ⚠ ORACLE-seed (config.role_slots); a
clean-background CEILING — the *same* binder gives R²≈0 on Pac-Man's dense field. FA.2.5 re-runs perceived-seed.
- **effector** — decode err 0.0px | R² nan  (n=13327)  ✗ ENCODED
- **movers** — decode err nanpx | R² nan  (n=0)  ✗ ENCODED

## DYNAMICS — rollout (4×3=12f) vs CV (median px, lower=better):
- overall: model 51.1 / CV 96.6  (m/CV 0.53) — CV near-oracle on smooth coasting frames
- **@junction (direction changes, the discriminating test): model 52.7 / CV 117.7  (n=20616)  ✓ model beats CV**
## ROLE — effector action→disp R² 0.16  ✗  (LOW — effector agency is masked where the action often produces no Δposition: Combat rotates in place; Pac-Man is wall-blocked in the maze)

GATE: continuants ✗ · collapse ✗ (slot-std 0.13) · junction-beats-CV ✓ · agency ✗
VERDICT: RED — the pathological collapse or the dynamics gate failed — see above.
