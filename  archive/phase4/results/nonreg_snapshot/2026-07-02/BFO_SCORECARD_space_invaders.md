# BFO SCORECARD — space_invaders  (FA unified world model wm_space_invaders.pt · field-masked recon)

slot-std 1.35 (HEALTHY — was 0.067 on the forked model)

## CONTINUANTS — position from the bound latent (readout R², 84-px)
- **effector** — decode err 0.7px | R² 1.00  (n=14304)  ✓ ENCODED
- **movers** — decode err 0.7px | R² 1.00  (n=79382)  ✓ ENCODED

## DYNAMICS — rollout (4×3=12f) vs CV (median px): all 3.7/0.0 (m/CV 98.32) · @junction 5.1/10.0 (n=3804)
## ROLE — effector action→disp R² 0.99

VERDICT: PASS — continuants ENCODED; slot-std 1.35.
