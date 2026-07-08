# A3 — DECOMPOSITION ABLATION (pong, oracle state)

| rung | WIN% (n) | vs random | value std(V) |
|---|---|---|---|
| 1. flat multi-channel | **100%** (60/60) | 0% | 0.018 |
| 2. + subgoal shaping | **73%** (44/60) | 0% | 0.032 |
| 3. + predictive credit | **0%** (0/60) | 0% | 0.016 |
| 4. + WTA-selector policy | **0%** (0/60) | 0% | 0.016 |

Baseline flat = 100% / std 0.018. Decomposition helps iff a lower rung lifts WIN% AND un-collapses std(V) ≫ 0.01. (Rung 3 predictive credit pending if rung 2 shows signal.)
