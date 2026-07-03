# BFO SCORECARD — pacman  (FA unified world model wm_pacman.pt · field-masked recon)

slot-std 0.07 (COLLAPSED — was 0.067 on the forked model)

## CONTINUANTS — position from the bound latent (readout R², 84-px)
- **effector** — decode err 26.0px | R² -0.01  (n=5159)  ✗
- **movers** — decode err 18.9px | R² -0.00  (n=21797)  ✗

## DYNAMICS — rollout (4×3=12f) vs CV (median px): all 20.6/11.6 (m/CV 1.78) · @junction 17.6/17.5 (n=3802)
## ROLE — effector action→disp R² 0.04

VERDICT: RED — continuants NOT encoded; slot-std 0.07.
