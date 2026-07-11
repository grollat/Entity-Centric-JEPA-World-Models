# STEP 1+2 — adaptive (necessity-gated) sub-goal decomposition, 4 games (oracle, n=60)

| game | candidate protos | RECRUITED | flat WIN% | adaptive WIN% | flat std → adaptive std |
|---|---|---|---|---|---|
| pong | 4 | **2** | 100% | 0% | 0.019 → 0.019 |
| breakout | 4 | **4** | 100% | 100% | 0.352 → 0.234 |
| combat | 11 | **6** | 60% | 50% | 0.009 → 0.040 |
| space_invaders | 4 | **4** | 58% | 65% | 0.121 → 0.088 |

PASS iff dense-reward games (pong/breakout/SI) recruit ≈0 and stay at flat WIN% (INERT), while Combat recruits >0 and keeps its un-collapse. Adaptive DEPTH is data-driven (recruit only barren-progress regions).
