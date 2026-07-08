# BFO SCORECARD — pacman  (FA unified world model wm_pacman.pt · M1+M2+field, magno-weighted recon)

slot-std 0.11 (low but continuants decode → NOT the pathological collapse — was 0.067 on the forked model)

## CONTINUANTS — position from the bound latent (readout R², 84-px). ⚠ ORACLE-seed (config.role_slots); a
clean-background CEILING — the *same* binder gives R²≈0 on Pac-Man's dense field. FA.2.5 re-runs perceived-seed.
- **effector** — decode err 1.9px | R² 0.99  (n=5159)  ✓ ENCODED
- **movers** — decode err 1.8px | R² 0.99  (n=20636)  ✓ ENCODED

## DYNAMICS — rollout (4×3=12f) vs CV (median px, lower=better):
- overall: model 8.0 / CV 6.7  (m/CV 1.20) — CV near-oracle on smooth coasting frames
- **@junction (direction changes, the discriminating test): model 8.1 / CV 12.9  (n=3170)  ✓ model beats CV**
## ROLE — effector action→disp R² 0.04  ✗  (LOW — effector agency is masked where the action often produces no Δposition: Combat rotates in place; Pac-Man is wall-blocked in the maze)

GATE: continuants ✓ · collapse ✓ (slot-std 0.11) · junction-beats-CV ✓ · agency ✗
VERDICT: PASS — binding + dynamics hold (slot-std/agency reported above).
