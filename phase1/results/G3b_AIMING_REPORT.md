# G3b — aiming necessity test: NOT established, but localized to slot-precision (not planning/bricks/english)

## Verdict
The routed-aiming necessity test does NOT establish necessity with the current model — and the cause
is cleanly localized: **the slot-precision ceiling compounding over a long open-loop routed shot**, NOT
planning, NOT bricks, NOT english. The pre-registered "WM ≪ ORACLE ⇒ precision" reading holds.

## Result (bounce-required band, n=26 targets across 12 sparse boards)
| planner | hit-rate | meaning |
|---|---|---|
| REACTIVE (paddle-under-ball, no aim) | **0.00** | band is discriminating — reaction can't route to any |
| RANDOM | 0.00 | floor |
| **WM-MPC** (combined model: wall+brick+english) | **0.12** | aims, but precision-limited |
| ORACLE-MODEL (same MPC, rolls TRUE sim) | **1.00** | task solvable; planning machinery correct |
- GATE 0 (precheck): band non-empty (verified before the run).
- GATE 1 (necessity): WM 0.12 ≈ REACTIVE 0.00 → not established.
- GATE 2 (planning vs precision): WM/ORACLE = 0.12 → the limiter is PRECISION, not planning.
- S0 (composition): PASS — combined model preserves brick 0.79, english 0.97, core ‖Δ‖ 0.

## Why (localized, pre-registered)
ORACLE-MODEL = 1.00 proves (a) every bounce-required target IS reachable, and (b) the MPC machinery
(search paddle offsets → roll → score target break → execute) is correct. So the WM's 0.12 is NOT a
planning failure and NOT a band-empty artifact. It is the **trajectory-precision ceiling**: a routed
shot to a bounce-required target is a ~22-step OPEN-LOOP rollout (paddle english → up → wall bounce →
brick). The model's per-segment precision is good (english corr 0.97; brick trajectory within the
±18.5px catch tol over ~5 steps), but ~12px error **compounds** over 22 steps past the ~23×10px target
cell, so the model ranks the wrong offset. Re-basing (MPC) cannot help — the aim is committed at the
paddle bounce, before the routed flight.

## What this means for the working agent
Every capability the agent needs is built and validated, and they COMPOSE (S0): the entity dynamics
extend by adding masked, frozen-core conditioning modules (wall / brick / english), not by retraining.
The task is solvable (oracle 1.00) and reaction-impossible (reactive 0.00). The ONLY thing between
"all the pieces" and "the working agent that plans what reaction can't" is **long-horizon open-loop
trajectory precision** — the same slot-precision ceiling (0.79 one-step / 81% single-bounce / ~12px)
that was shelved during the velocity-precision arc. It now has a clear, motivated target: a routed
aim needs the predicted multi-bounce path accurate to within ~a brick cell over ~20 steps.

## Next (per the pre-registered reading)
Reconnect the SHELVED velocity-precision thread — NOW well-motivated as the final blocker to necessity,
not a baseline-vs-oracle abstraction. The concrete bar: routed-shot trajectory accurate enough that the
WM ranks the correct offset, i.e. WM-on-band ≫ reactive. Then rerun G3b. (Per the 2026-06-11 ordering,
the GENERALIZATION ladder and sample-efficiency curve still come after the working agent.)

## Artifacts
`jepa/g3b_aiming_full.py` (combined model + S0 + MPC + baselines); `results/g3b_aiming.npz` (per-episode:
target, #bounces, picked offset, WM/oracle/reactive/random outcomes); `results/g3b_aiming_output.txt`.
Combined from independently-validated modules: `jepa/g2b_v2.1.pt` (brick) + `jepa/g3b_english.pt` (english).
