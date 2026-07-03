# BFO SCORECARD — pong  (FA unified world model wm_pong.pt · field-masked recon)

slot-std 0.47 (HEALTHY — was 0.067 on the forked model)

## CONTINUANTS — position from the bound latent (readout R², 84-px)
- **effector** — decode err 0.8px | R² 1.00  (n=14304)  ✓ ENCODED
- **movers** — decode err 1.1px | R² 1.00  (n=28608)  ✓ ENCODED

## DYNAMICS — rollout (4×3=12f) vs CV (median px): all 2.3/0.0 (m/CV 95086.01) · @junction 6.4/17.4 (n=203)
## ROLE — effector action→disp R² 0.95

VERDICT: PASS — continuants ENCODED; slot-std 0.47.
