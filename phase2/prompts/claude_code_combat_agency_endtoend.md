# Claude Code — Combat build-6: close agency end-to-end (drop the oracle)

## Why
Build-5 proved Combat agency is learnable: on the clean proto-object orientation read, per-step action→Δθ
is +0.59 (SNR 23×), and a retrain with **oracle** routing made the predictor use the action
(true-action 0.131 < NOOP 0.225, vs build-4's 0.160≈0.161). Oracle routing was a diagnostic crutch to
isolate the routing-dilution factor. To declare Combat agency solved **in-thesis**, re-gate **without the
oracle**, using a real belief — and the belief should now be much better than build-3's 66%, because
P(slot=player) is computed from action↔Δθ and Δθ is the signal we just fixed. The window bug and the
routing dilution are **coupled**; fixing the read should sharpen the belief for free.

## Precondition (verify before retraining — a bug was found after build-5)
Deploy the **bug-fixed** read: the barrel-out-of-game-window bug that prevented the angular read on
straight phases is fixed (the `combat_pose_improved.gif` version — proto-obj θ now tracks true across
straight AND turning, `|o|≈0.46–0.63`, no collapse). **Confirm on the training rollouts that est-θ tracks
true-θ across both straight and turning phases (no straight-phase collapse) before training** — build-6
must train on a verified-clean target, not assume it.

## Method
1. **Deploy the proto-object orientation read** (build-5's locate-by-motion / delimit-by-contour-bounded-
   appearance, with the barrel-in-window fix) in the seed + slot state. Use **moments for Δθ** (barrel-vec's
   360° wrap gives sign-flip noise in the difference; reserve barrel-vec for absolute heading later).
2. **Recompute the belief on the clean read FIRST (the coupling check).** Compute P(slot=player) from
   action↔(translation, clean Δθ) over the trailing window and **report its accuracy vs build-3's 66%**.
   Prediction: it sharpens substantially with no new machinery. Only if it doesn't, reach for sharper
   accumulation (longer window / lower temperature).
3. **Soft-route the action by the belief** (build-3's backward-compatible `route=P`), retrain the
   pose-state predictor on the clean read.
4. **Re-gate WITHOUT oracle:** orientation-pred true-action vs NOOP. Target: **true ≪ NOOP, approaching
   the oracle margin** (0.131 vs 0.225).

## Decisive gate
- **PASS:** without oracle, true-action ≪ NOOP (within ~the oracle margin) ⇒ **Combat agency is solved
  end-to-end in-thesis** — no oracle, no per-game cue, the deployed belief drives it.
- Report the achieved belief accuracy (the coupling result) alongside the gate.

## Capstone (gate passed; run this to close Combat) — full scene gate on the end-to-end model
Run the **full decorrelated rollout / separation gate on the end-to-end model** (proto-object read + soft
belief, no oracle): tank/opponent/shell separation + rollout error competitive. With perception ✓
(motion-coherence localizer), identity-for-scene ✓ (swap-cost: scene prediction permutation-equivariant),
readout ✓ (pose-state variance 0.20), and now agency ✓ (build-6), this closes Combat as the N=3 result.
Two things to measure (the agency gate tested Δθ; the capstone tests the FULL scene under the
tracker-limited belief):
- **Does the 50%-global belief degrade scene rollout?** The action is correctly routed on turn frames but
  mis-routed on ~half the straight frames (where it's translation). **Decompose the rollout error by
  belief-correct vs belief-wrong frames** to see whether the tracker limitation (66% identity) costs scene
  quality. (Swap-cost predicts ~0 for scene; this is where that prediction is tested end-to-end.)
- **Orientation fidelity — the fair test.** Report **TRUE vs CV at TURN-ONSET frames**, not aggregate.
  Aggregate CV wins on smooth turning (expected); the onset is orientation's "bounce" — CV must fail there
  and the action-conditioned predictor should win, exactly as the ball beats CV at bounces. Frame it like
  the existing Breakout/Pong dynamics result.

If the separation gaps are positive and the rollout is competitive (with the two caveats reported
honestly — tracker-limited belief, orientation beats CV at onsets), Combat is the bound N=3 result; the
remaining residual (tracker identity 66%) is a named, tractable sharpening (belief-driven re-ID on the
clean 97%-discriminative read), not a blocker.

## No-regression (REQUIRED)
Pong/Breakout: the proto-object read + belief routing must reduce to existing behavior where rotation is
absent / the effector is cleanly identified (soft belief ≈ one-hot there). Report effector-hit + the
closed-game gates before/after — a strict generalization, nothing may move.

## Off-ramp (honest)
If the sharpened belief still leaves true ≈ NOOP, the **routing dilution is the binding constraint** and
the residual is identity/belief quality (a known, tractable thread — and build-3's soft routing degrades
gracefully). Report the belief accuracy achieved and whether soft routing recovers partial agency. This is
NOT an observability floor (build-5 settled that) — it localizes to the belief, the last tractable factor.

## Do NOT
- No oracle in the deployed/gated path — oracle was build-5's diagnostic only.
- Moments for Δθ; barrel-vec only for absolute heading. Proto-object read is game-general (no
  tank/value template).
- No sprite bump / resolution change (build-5: 5px adequate once the window includes the barrel).
- Architecture FROZEN except the retrain; phase-1 regression intact (base Breakout bit-identical).
- Per-slot distributions; gate is slot-space (orientation-pred), as in build-4/5.

## Persist
`results/combat_agency_endtoend.npz`: belief accuracy on the clean read (vs 66%), the no-oracle gate
(true vs NOOP vs CV), capstone separation/rollout if run, Pong/Breakout no-reg. Update
`SEED_ROBUSTNESS_REPORT.md`, `LEDGER.md`, `PHASE3_COMBAT_PLAN.md`, memory.

## Transferable result
Combat agency closed **end-to-end in-thesis** — the proto-object (object-based-attention) orientation read
feeds a clean Δθ that both (a) lets the predictor learn action→orientation and (b) sharpens the agency
belief that routes the action — no oracle, no per-game cue. With it, all four Combat layers pass and Combat
becomes the (hard, convincing) N=3 result. Or a precise localization to belief quality as the last factor,
banked — never an observability wall.
