> ⚠️ SUPERSEDED (2026-06-13) by `claude_code_GEN2_writeability_depletion.md`. The oracle control here
> caught a 4th confound — a stride-3 model vs a stride-1 erase event (time-resolution mismatch). The
> write is not isolable from the rollout; the successor measures it as stride-3 depletion +
> bounce-consistency. Kept for the confound history + negative-control design. Do NOT implement this one.

# Claude Code — GEN2 writeability: measure the entity→environment write (honestly this time)  [SUPERSEDED]

## Why this is its own pass
The bounce (environment→entity) is banked at 0.91 on the full-scene residual field. The OTHER arrow —
the ball erasing a brick, *entity→environment* — is unmeasured after **three confounds**
(mask-hole → location-regression → low-variance target). The pattern says a rushed 4th probe just
confounds again, so this pass does ONE thing: **measure the write rigorously, with the confound-traps
built in as negative controls.** No new capability work, no routing — just an un-foolable number.

Why the write matters: it only bites in **rollout** (no future frames → the field is carried as
predicted state). Without it the model bounces the ball off bricks that are already destroyed, so every
multi-step plan over a depleting board is wrong. It is the *enactment* of the `brick_destroy` occurrent —
the thing that makes this a world model (mutable persistent state), not a reactive bounce predictor.

## The three confounds and how each is defeated (this is the whole design)
| confound | what it faked | defeat |
|---|---|---|
| low-variance target | "nothing ever flips" scores ~99% (1 of ~48 cells flips) | **score CONTACT cases only**; metric = flip-recall/precision, never pooled accuracy |
| location-regression | "where did the field change" = re-predicting ball position | metric = **did the RIGHT cell go empty** (flip-recall), conditioned on contact, not a location regression |
| single-step triviality | true ball + true field → flip is near-deterministic, hides rollout failure | **measure in ROLLOUT** on the model's OWN predicted ball + carried field, no future pixels |

A pass must ALSO beat two explicit negative controls (below), so it's provably not a fourth confound.

## DISCIPLINE
- Pixels-only on the model path; true state ONLY inside the eval/metric (yardstick). Frozen
  binder/predictor/encoder; the only trained part is the small write head on the full-scene residual.
- Field = the full-scene conv residual (the banked construction). Routing pinned to BALL_SLOT.
- Pre-registered bars; report numbers, hold before banking. This pass does NOT close rung 2.

## STAGE 0 — target audit (kill the bad-target root before anything trains)
Before measuring a model, verify the *ground-truth write target* is correct — the confounds have twice
been bad targets, not bad models:
- **Timing:** does a brick clear the SAME tick the ball contacts it, or next tick? Define the flip as
  occupied(t) → empty(t+1) consistent with the sim (this was the G2b occupancy-timing bug). State it.
- **Positives exist:** count contact cases (cells that actually flip) in the held-out set. If too few to
  estimate recall (<~a few hundred), widen the data (sparse/clearing episodes) BEFORE measuring.
- **Determinism check (the ceiling):** given TRUE ball position + TRUE occupancy, apply the flip rule —
  this oracle should score ~1.0 recall. If it doesn't, the target/metric is wrong; fix here, not later.
Artifact: `results/gen2_write_target_audit.npz`.

## STAGE 1 — the metric: contact-cases flip-recall in rollout
Roll the model forward K steps from a seed (model's own predicted ball + the carried/predicted field,
**no future frames**). For each step, the write head predicts the next field; compare to the true field.
- **Primary metric — flip-recall on contact cases:** of the cells that TRULY flip occupied→empty over
  the rollout, the fraction the model's carried field also flips. Plus **flip-precision** (of the cells
  the model flips, the fraction that truly flip) — so it can't win recall by flipping everything.
- **Downstream metric — depletion tracking:** over the K-step rollout, does the model's carried brick
  count track the true brick count (board depletes correctly)? Report mean abs error in cells.
- Report a recall/precision curve over rollout step (does the write hold up as the ball position drifts).

## STAGE 2 — negative controls (a pass must beat these, or it's a fourth confound)
1. **Null "nothing flips":** predict the field never changes. Must score **~0 flip-recall** (proves the
   metric actually sees the positives — if the null scores high, the metric is still pooled wrong).
2. **Location-regression shortcut:** flip whatever cell the (decoded) ball currently occupies, ignoring
   occupancy/erasure dynamics. Measure its recall/precision. The real write head must **beat this
   decisively** — otherwise "writeability" is just re-reading ball position and there's no enactment.
3. **Oracle (Stage 0 ceiling):** true ball + true field flip rule (~1.0). The model's gap to oracle is
   the real writeability number.
Report all three alongside the model. The headline isn't "recall = X"; it's "recall = X, **null ~0,
shortcut = Y, model ≫ Y, oracle ~1.0**."

## STAGE 3 — verdict + fail-localization (HOLD; do not fix in this pass)
Pre-registered read:
- model flip-recall clears the bar AND beats the shortcut decisively AND depletion tracks within tol →
  **writeability measured-OK** → the coupling is complete on the pinned-routing setup → next is rung-3
  routing.
- model ≈ shortcut → the write isn't enacting erasure, it's echoing ball position → **localize:**
  (a) can the residual even *express* the change? (linear-decode the flip from the residual at the
  contact cell — a representational check); (b) is it rollout drift (ball position leaves the true cell
  over K steps)? (c) is it the rare-event/target-density training signal? Each has a different fix —
  report which, don't patch. The **temporal-diff channel** (differential field read) is the pre-aimed
  fix if (a) shows the residual doesn't surface the change.
- depletion drifts but one-step recall is fine → compounding/rollout problem, not the write head itself.

## What to report back (one screen, then HOLD)
Target audit (timing, #positives, oracle ceiling) · flip-recall + precision (model / null / shortcut /
oracle) · depletion-tracking error over K steps · verdict (measured-OK / echoes-ball-position +
localized limiter). Rung 2 still needs routing (rung 3) + closed-loop/de-privilege/BFO receipt after this.

## Guardrails
- Never report pooled accuracy over all cells — contact-cases flip-recall only.
- A pass REQUIRES beating the null and the location-regression shortcut; capability-without-controls is
  not a pass (the slot-reliance lesson: an un-controlled metric is a fourth confound waiting to happen).
- Measure in rollout, not single-step-with-true-inputs.
- Don't start routing or the differential-channel fix here — measure first, localize, hold.

## Artifacts
`jepa/gen2_writeability.py` · `results/gen2_write_target_audit.npz` · `results/gen2_write_rollout.npz`
(model/null/shortcut/oracle recall+precision, depletion curve). New training = only the small write head
if it isn't already trained; everything else frozen.
