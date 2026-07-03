# Claude Code — GEN2 writeability as stride-3 depletion + bounce-consistency

> Supersedes `claude_code_GEN2_writeability.md` (the standalone flip-recall probe). Reason: the write
> resisted measurement FOUR times, and the cause has now localized to a **time-resolution mismatch** —
> the model rolls at **stride-3**, brick erasure is a **stride-1** event, so every per-tick target is
> unfair to a per-stride model and every per-stride flip metric collapses to the location heuristic.
> The fix is not a fifth isolated probe: **writeability is not isolable from the rollout.** Measure it
> where it is used — stride-3 depletion + bounce-consistency — which is also the closed-loop measurement.

## The reframe
The write (entity→environment) only matters in **rollout**: as the model rolls forward with no future
frames, the carried field must deplete as the ball destroys bricks, AND the bounce must respect the
depletion (stop bouncing off retired bricks). So stop asking "did the right cell flip" in isolation
(location-confounded at stride-3) and ask the operational question: **does the board deplete correctly,
and does the read↔write stay consistent, as the model rolls at its own stride.** This measurement
largely *is* the closed-loop field check — so passing it collapses two open items into one.

## DISCIPLINE
- **Stride-3 native only.** Never score a per-tick (stride-1) target against the strided model.
- Field = the banked full-scene conv residual. Routing pinned to BALL_SLOT. Frozen core; only the small
  write head trains. Pixels-only on the model path; true state ONLY in the eval/metric (yardstick).
- Pre-registered bars + negative controls; HOLD before banking. This pass measures + localizes; it does
  not start rung-3 routing.

## STAGE 0 — static-decode mechanism precheck (cheap; gates everything)
Before measuring *enactment*, check the write is *representable* — the legitimate half of the old
"option (a)", done WITHOUT off-dynamics stride-1 rolling:
- On contact cases, **linearly/logistically decode "this contact cell flips occupied→empty"** from the
  full-scene residual at the contact location (true ball + true occupancy as the yardstick inputs).
- **PASS** (decode ≫ chance, e.g. bal-acc ≥ 0.75 on contact cases): the residual carries the erase
  signal → the mechanism exists → measure enactment (Stage 1+). **FAIL**: the residual cannot express
  the flip → enactment is moot; the **temporal-diff / differential channel** is the pre-aimed fix —
  STOP and report, do not measure rollout enactment of something unrepresentable.
- Artifact: `results/gen2_write_decode_precheck.npz`. (~minutes, no training.)

## STAGE 1 — stride-3 depletion tracking (the operational number)
Roll the model K stride-steps from a seed (its OWN predicted ball + carried/predicted field, no future
frames). At each stride checkpoint compare the carried field to the true board:
- **Depletion MAE:** |carried brick-count − true brick-count| over K steps (and per-cell board
  agreement / IoU).
- **Oracle ceiling (proper, ~1.0):** the **stride-3 traverse-flip** — flip every cell the TRUE ball
  crosses during the 3 ticks of each step. This is the well-posed stride-3 target; the model's gap to it
  is the real writeability number. (A ~1.0 oracle is correct — it confirms the task is well-posed at the
  model's resolution; the discriminating signal lives in Stage 2, not in matching this.)
- **Negative control (location shortcut):** flip the DECODED ball's stride-path with NO occupancy
  gating. The model must **beat this** — if model ≈ shortcut, "writeability" is just ball-path echo and
  there is no real enactment (report it as such).

## STAGE 2 — bounce-consistency (the non-trivial part: read↔write agreement)
This is where real writeability separates from the location heuristic. In rollouts where a brick is
destroyed mid-trajectory:
- **Ghost-bounce rate:** does the model bounce the ball off a cell it has already retired? Should be
  LOW. (High ghost-bounce = the write isn't causally feeding the read — the field updates on paper but
  the bounce ignores it.)
- **Pass-through-after-destroy:** after the model retires a brick, the predicted ball should pass
  through that now-empty cell; measure the rate vs truth.
- This couples the banked bounce (read) to the write: the carried depletion must causally change the
  subsequent bounce. It's the genuinely hard, non-location signal and the reason writeability matters.

## STAGE 3 — verdict, fold-in, fail-localization (HOLD)
Pre-registered read:
- depletion MAE within tol over K steps **AND** beats the location shortcut decisively **AND** low
  ghost-bounce (read respects the write) → **writeability measured-OK**, at the model's own resolution,
  and **this discharges most of the closed-loop field check** — what remains for closed-loop is
  de-privileging the *initial* field (from pixels) + clearing-rate + the BFO-residual receipt.
- Stage 0 passed (representable) but depletion drifts / ghost-bounce high → it's **enactment**, not
  representation: localize to (a) write-head training signal (rare-event/target-density — supervise dense
  next-field, not sparse change), or (b) rollout drift (predicted ball leaves the true cell over K
  steps, a precision-compounding issue, not a write bug). Report which; do NOT patch this pass.
- Stage 0 failed → representational: the differential channel is the fix (separate pass).

## What to report back (one screen, then HOLD)
Stage 0 decode (representable? bal-acc) · depletion MAE over K steps (model / location-shortcut /
oracle~1.0) · ghost-bounce + pass-through rates · verdict (measured-OK & closed-loop largely discharged
/ enactment-limited + localized cause / unrepresentable). Rung 2 remaining after this: rung-3 routing,
then de-privilege + clearing-rate + BFO receipt.

## Guardrails
- Stride-3 targets only — no per-tick flip metric against the strided model (that's the 4th confound).
- A pass REQUIRES beating the location shortcut AND low ghost-bounce — depletion-matching alone can be
  the location heuristic; the read↔write consistency is the real test.
- Static-decode precheck gates: don't measure enactment of an unrepresentable signal.
- Don't start rung-3 routing or build the differential channel here — measure, localize, hold.

## Artifacts
`jepa/gen2_writeability_depletion.py` · `results/gen2_write_decode_precheck.npz` ·
`results/gen2_depletion_rollout.npz` (depletion MAE + ghost-bounce/pass-through, model/shortcut/oracle).
New training = only the small write head if not already trained; everything else frozen.
