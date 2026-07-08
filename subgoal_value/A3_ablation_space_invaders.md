# A3 — DECOMPOSITION ABLATION (space_invaders, oracle state)

| rung | WIN% (n) | vs random | value std(V) |
|---|---|---|---|
| 1. flat multi-channel | **47%** (28/60) | 33% | 0.106 |
| 2. + subgoal shaping | **53%** (32/60) | 33% | 0.096 |
| 3. + predictive credit | **83%** (50/60) | 33% | 0.078 |
| 4. + WTA-selector policy | **73%** (44/60) | 33% | 0.078 |

Baseline flat = 47% / std 0.106. Decomposition helps iff a lower rung lifts WIN% AND un-collapses std(V) ≫ 0.01. (Rung 3 predictive credit pending if rung 2 shows signal.)
