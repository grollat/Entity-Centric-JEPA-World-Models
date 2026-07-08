# STEP 1+2 — adaptive (necessity-gated) sub-goal decomposition, 4 games (oracle, n=60)

| game | candidate protos | RECRUITED | flat WIN% | adaptive WIN% | flat std → adaptive std |
|---|---|---|---|---|---|
| pong | 2 | **0** | 100% | 100% | 0.018 → 0.018 |
| breakout | 4 | **4** | 100% | 100% | 0.310 → 0.216 |
| combat | 12 | **11** | 32% | 55% | 0.020 → 0.068 |
| space_invaders | 4 | **4** | 60% | 75% | 0.119 → 0.102 |

PASS iff dense-reward games (pong/breakout/SI) recruit ≈0 and stay at flat WIN% (INERT), while Combat recruits >0 and keeps its un-collapse. Adaptive DEPTH is data-driven (recruit only barren-progress regions).
