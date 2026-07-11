# FA.2.5 NON-REGRESSION — PERCEIVED deployed controller (no oracle on the deployed path)

DEPLOYED path = proposer detections → agency effector → mover salience → velocity → M2 heading → learned
value/AWR → action. g.info is NOT read for any action (only the eval-only ADAPT win() scorer). Data-gen uses
the ADAPT heuristic as a demonstration TEACHER (may read g.info — it is the data source, not the deployed
agent; random-action data trains the world model but gives the planner no competent action to imitate).

| game | PERCEIVED WIN% (n) | random | oracle-state baseline |
|---|---|---|---|
| pong | **0%** (0/24) | 0% | 100% |
| breakout | **100%** (24/24) | 17% | 100% |
| combat | **29%** (7/24) | 25% | 58% |
| space_invaders | **62%** (15/24) | 17% | 75% |
| pacman | **58%** (14/24) | 29% | —% |

PASS = every game beats its random floor with the PERCEIVED controller (no oracle). The gap to the
oracle baseline is the honest cost of perception.
