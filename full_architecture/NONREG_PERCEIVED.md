# FA.2.5 NON-REGRESSION — PERCEIVED controller, NO ORACLE (end-to-end)

State = proposer detections → agency effector → mover salience → velocity (NO g.info on the deployed path;
g.info only in the eval-only win() scorer). Same value+AWR code as the oracle non-reg. Play capped at
1500 steps (perception is per-frame). Honest gap vs the oracle-state controller is expected.

| game | PERCEIVED WIN% (n) | random | oracle-state baseline |
|---|---|---|---|
| pong | **0%** (0/24) | 0% | 100% |
| breakout | **0%** (0/24) | 0% | 100% |
| combat | **8%** (2/24) | 25% | 58% |
| space_invaders | **100%** (24/24) | 100% | 75% |

PASS = every game beats its random floor with the PERCEIVED controller (no oracle). The gap to the
oracle baseline is the honest cost of perception.
