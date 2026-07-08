# A2 — Pac-Man perceived-seed probe (proposer_pacman vs eval-only groundtruth)

- **GHOST recall (the movers that must become slots): 86%** (5692/6624)  [bar ≳70%]
- Pac-Man (effector) recall: 99% (1635/1656)
- precision: 56%  ·  median match err: 3.5px
- mean detections/frame: 6.9

Pellets + walls are FIELD (carried by the W3 occupancy field), not slots → excluded from recall.
Go/no-go: ghost recall ≳0.7 ⇒ the ghost mover-slots can be seeded → build the controller (A3/A4).
