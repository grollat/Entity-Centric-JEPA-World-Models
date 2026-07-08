# A3 — DECOMPOSITION ABLATION (breakout, oracle state)

| rung | WIN% (n) | vs random | value std(V) |
|---|---|---|---|
| 1. flat multi-channel | **100%** (60/60) | 8% | 0.356 |
| 2. + subgoal shaping | **100%** (60/60) | 8% | 0.244 |
| 3. + predictive credit | **100%** (60/60) | 8% | 0.186 |
| 4. + WTA-selector policy | **100%** (60/60) | 8% | 0.186 |

Baseline flat = 100% / std 0.356. Decomposition helps iff a lower rung lifts WIN% AND un-collapses std(V) ≫ 0.01. (Rung 3 predictive credit pending if rung 2 shows signal.)
