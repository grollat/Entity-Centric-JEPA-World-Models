# STEP 3 — reachability recruitment + goal-arbitration (oracle, n=60)

| game | recruited | flat AWR | sub-goal AWR | GOAL-ARBITRATION |
|---|---|---|---|---|
| pong | 2 | 100% | 0% | **0%** |
| breakout | 4 | 100% | 100% | **0%** |
| combat | 12 | 52% | 53% | **25%** |
| space_invaders | 4 | 60% | 58% | **92%** |

PASS iff arbitration is INERT on dense games (pong/breakout/SI ≈ flat AWR) AND FUNCTIONAL on Combat (≥ flat AWR, ideally ≥ sub-goal AWR). Arbitration acts by 1-step progress, not exponentiated advantage.
