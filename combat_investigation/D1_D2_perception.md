# COMBAT PERCEIVED-STATE DIAGNOSTIC (D1 + D2a) — measured vs eval-only groundtruth

## D1 — is the right thing in the state? (8 eps)
- effector-channel correct (agency pick within 6px of true green tank): **82%** (1709/2089)
- OPPONENT in a selected mover slot (within 8px): **100%** (2089/2089)
- recall by role (in ANY present detection): effector 100% · opponent 100% · shells 116%
- of the KG selected 'movers', fraction that are STATIC (near no true entity): **45%** (2977/6646)

## D2a — presence inversion + does motion/chroma separate movers from static field?
- proposer PRESENCE: true movers mean 0.89 (med 1.00, n=4137) vs STATIC field mean 0.41 (med 0.17, n=10004)  → ok
- MAGNO (motion) at detection: movers mean 0.120 vs static 0.001  → separates ✓
- CHROMA (|colour|) at detection: movers mean 0.154 vs static 0.045  → separates ✓
