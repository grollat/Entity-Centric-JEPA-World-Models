# G3b — aiming necessity test: NOT established, but localized to slot-precision (not planning/bricks/english)

## Verdict
The routed-aiming necessity test does NOT establish necessity — NOT EVEN IN KIND. At a robust sample
(n=84) the WM-planner (0.05) is statistically indistinguishable from reactive (0.00, Fisher p=0.12) and
barely above random (0.02). The cause is cleanly localized: **the slot-precision ceiling, and it is
SEVERE over a long open-loop routed shot** — not "optional polish," but the thing that drops the WM to
the noise floor. NOT planning, NOT bricks, NOT english (oracle-model = 1.00 proves task + machinery).
Honest correction: the thin 12-board read (WM 0.12) suggested "necessity in kind"; the robust run
refuted it (the small sample lied — the gate-4 mean/thin-N lesson). We do not bank the unsupported claim.

## Result (bounce-required band, n=84 targets across 40 sparse boards — robust)
| planner | hit-rate | meaning |
|---|---|---|
| REACTIVE (paddle-under-ball, no aim) | **0.00** (0/84) | band is discriminating — reaction can't route to any |
| RANDOM | **0.02** (2/84) | floor (occasional lucky route) |
| **WM-MPC** (combined model: wall+brick+english) | **0.05** (4/84) | at the noise floor — NOT distinguishable from random/reactive |
| ORACLE-MODEL (same MPC, rolls TRUE sim) | **1.00** | task solvable; planning machinery correct |
- **Fisher exact WM(4) vs REACTIVE(0): p = 0.12 — NOT significant.** Cannot claim "necessity in kind."
- The thin 12-board read (WM 0.12) was small-sample noise; the robust 84-target run REVERSED it to 0.05
  (≈ RANDOM 0.02). Caught before the writeup — the gate-4 mean/thin-N lesson again.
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
