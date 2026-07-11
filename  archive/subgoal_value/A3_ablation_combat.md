# A3 — DECOMPOSITION ABLATION (combat, oracle state)

| rung | WIN% (n) | vs random | value std(V) |
|---|---|---|---|
| 1. flat multi-channel | **37%** (22/60) | 17% | 0.022 |
| 2. + subgoal shaping | **63%** (38/60) | 17% | 0.065 |
| 3. + predictive credit | **60%** (36/60) | 17% | 0.026 |
| 4. + WTA-selector policy | **33%** (20/60) | 17% | 0.026 |

Baseline flat = 37% / std 0.022. Decomposition helps iff a lower rung lifts WIN% AND un-collapses std(V) ≫ 0.01. (Rung 3 predictive credit pending if rung 2 shows signal.)
