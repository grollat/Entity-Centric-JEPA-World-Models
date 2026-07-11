# Claude Code — GEN2 differential field channel: make erasure representable

## Why
The writeability chase localized cleanly: erasure decodes at **0.647** from the static field read vs
occupancy's **0.998** (n=88k, 226 flips). The field carries *presence* (level) but not *change*. Erasure
is a temporal-change event, so the fix is pre-aimed and mechanistically sensible: **add a temporal-diff
channel to the field read** so the change is representable. The model already computes motion for binding
(`motion_conv` on frame-diffs) — the field read just doesn't use it.

This pass is gated and guarded: a cheap precheck decides if the channel actually makes erasure
representable BEFORE any rollout, and the banked wins (bounce 0.91, slot-reliance 35×) are protected by
explicit no-regression checks.

## Scope (one channel, minimal)
- **IN:** add a **temporal-difference channel** to the full-scene residual field read, re-run the
  representability precheck as the gate, no-regression on the banked results, then the (already-built)
  stride-3 depletion + bounce-consistency harness.
- **OUT:** spatial-contrast channel (the bounce is already 0.91, doesn't need it — don't bundle it).
  Rung-3 routing. Closed-loop de-privilege / clearing-rate / BFO receipt (come after).
- Field = full-scene conv residual (banked). Routing pinned to BALL_SLOT. Frozen core; train only the
  small coupling/write head. Pixels-only model path; true state eval-only.

## STAGE 1 — build the temporal-diff field channel
The field is the full-scene conv residual of the current frame. Add a **temporal-difference** field =
the residual (or conv map) of the frame-difference, i.e. what *changed* in the scene, computed the same
appearance-free way the binder's `motion_conv` already does (on the strided stack). Concatenate it to
the presence field so the read sees both **level** (is a brick here) and **change** (did it just go):
- field channels = `[ residual_presence (C) ⊕ residual_tempdiff (C') ]`, read by the existing continuous
  3×3 at the ball. Keep `C'` small/compact (the change signal is sparse — a few channels concentrate it;
  don't bloat the read).
- Stay stride-consistent: the temporal-diff is computed across the model's stride (the same stride the
  rollout uses), not per-tick — erasure is being made representable at the model's own time resolution.
- No new appearance/region constants; the temporal-diff is a generic differential operator (the proven
  motion primitive), pixels-only.

## STAGE 2 — GATE: re-run the representability precheck (the decision point)
Re-run the EXACT static-decode precheck (`gen2_write_decode_precheck`) on the augmented field:
linearly/logistically decode "this contact cell flips occupied→empty" from `[presence ⊕ tempdiff]` at
the contact cell, contact cases only.
- **PASS: bal-acc ≥ 0.75** (vs 0.647 presence-only) → erasure is now representable → proceed.
- **FAIL: < 0.75** → the temporal-diff channel as built doesn't surface the change. Localize before
  escalating: is the diff computed at the wrong stride? too compressed (raise `C'`)? read aperture too
  tight to catch the moved edge? Report the diagnosis; do NOT proceed to the rollout (same discipline
  that gated the original — don't measure enactment of an unrepresentable signal).
- Artifact: `results/gen2_write_decode_diff.npz` (bal-acc presence-only vs +tempdiff).

## STAGE 3 — NO-REGRESSION on the banked wins (guard before spending the rollout)
The new channel augments the read; it must not silently cost the banked results. Re-run with the
augmented field:
- **bounce present-bounce ≥ 0.88** (banked 0.91) and **ghost ≤ 0.06** — the temporal-diff channel must
  not degrade the read→entity bounce.
- **slot-reliance ≥ ~baseline (33–35×)** — zero the slots, prediction must still collapse. Adding a
  change channel must not let the predictor start reading entity dynamics off the field (the temporal
  field is exactly where ball *motion* lives, so this is the real risk — check it explicitly).
- If either regresses → the channel is leaking entity dynamics into the field; bottleneck `C'` harder or
  restrict the temporal-diff to the brick region's spatial support. Report; hold.

## STAGE 4 — writeability, finally measured (the waiting harness)
Only after Stages 2–3 pass, run the built stride-3 depletion + bounce-consistency harness
(`claude_code_GEN2_writeability_depletion.md`):
- **depletion MAE** over K stride-steps (model / location-shortcut / stride-3 traverse-oracle ~1.0);
- **bounce-consistency:** ghost-bounce rate (does the model stop bouncing off retired bricks) +
  pass-through-after-destroy — the read↔write agreement, the non-location signal;
- pre-registered: depletion within tol AND beats the location shortcut AND low ghost-bounce →
  **writeability measured-OK**, which also **discharges most of the closed-loop field check**.

## What to report back (one screen, then HOLD)
precheck bal-acc (presence-only 0.647 → +tempdiff ?) · no-regression (bounce, ghost, slot-reliance) ·
depletion MAE (model/shortcut/oracle) · ghost-bounce + pass-through · verdict. Rung-2 remaining after
this: rung-3 routing (now on a complete coupling, on a differential substrate that helps emergent
routing), then de-privilege + clearing-rate + BFO receipt.

## Guardrails
- The precheck (Stage 2) GATES the rollout — never measure enactment of an unrepresentable signal
  (the lesson that ended the 4-confound chase).
- No-regression (Stage 3) is mandatory before the rollout — protect bounce 0.91 and slot-reliance 35×;
  the temporal-diff channel is exactly where entity motion could leak, so slot-reliance is the key guard.
- Temporal-diff only; computed at the model's stride; compact `C'`; pixels-only, no region/value
  constants. Don't add spatial-contrast or start routing here.

## Artifacts
`jepa/gen2_differential_channel.py` (or extend the field module) · `results/gen2_write_decode_diff.npz` ·
`results/gen2_noregression_diff.npz` · `results/gen2_depletion_rollout.npz`. New training = only the
small coupling/write head on the augmented field; everything else frozen.
