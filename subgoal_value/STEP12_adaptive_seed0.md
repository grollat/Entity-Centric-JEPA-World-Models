# STEP 1+2 — adaptive (necessity-gated) sub-goal decomposition, 4 games (oracle, n=60)

| game | candidate protos | RECRUITED | flat WIN% | adaptive WIN% | flat std → adaptive std |
|---|---|---|---|---|---|
| pong | 2 | **0** | 100% | 100% | 0.017 → 0.017 |
| breakout | 4 | **3** | 100% | 100% | 0.347 → 0.239 |
| combat | 12 | **11** | 52% | 67% | 0.015 → 0.059 |
| space_invaders | 4 | **4** | 60% | 80% | 0.110 → 0.096 |

PASS iff dense-reward games (pong/breakout/SI) recruit ≈0 and stay at flat WIN% (INERT), while Combat recruits >0 and keeps its un-collapse. Adaptive DEPTH is data-driven (recruit only barren-progress regions).
