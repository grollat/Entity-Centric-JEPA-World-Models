# B-heavy v2 — joint field-conditioned predictor: FAIL, and it inverts the architecture bet

## Verdict: FAIL (gates 2, 3). The input-injection coupling underperforms the additive residual it
## was meant to replace. Evidence now favors additive-residual + enrichment, not joint input-conditioning.

## Cheap checks (committed before training)
- **n (collision-decisions per chosen-brick shot):** measured from 978 paddle→brick shots — n=0 (direct)
  87%, n=1 (one wall bounce) 12%, n≥2 ~1%. Typical multi-bounce aiming shot = **2 decisions** (wall+brick).
- **Gate-2 bar (derived):** p² = 0.80 → **per-case ≥ 0.89**. Committed before training.
- **Gate-1 baseline:** frozen-core wall/paddle bounce post-error 6.0–12.3 vs cv ~37 (80-window battery).

## Gates
| gate | result | status |
|---|---|---|
| 1 no-regression | v2 = frozen exactly out-of-brick-region (‖Δ‖ 0.0000) | ✅ core preserved |
| 2 per-case robustness | counterfactual present-bounce **0.39**, true-collision **0.66** (bar 0.89) | ❌ |
| 3 ghost-bounce | **0.48** (budget <0.05) | ❌ |

## The finding (inverts the spec's architecture bet)
- **The bounce is position-driven, not occupancy-driven.** Present-cell bounce rate (39%) is *lower* than
  empty-cell ghost-bounce rate (48%) — the predicted bounce is ~independent of the injected occupancy. The
  lightly-fine-tuned predictor (lr 3e-5) never learned to *read* the occupancy injected into its input;
  the occ_proj injection has incoherent effect.
- **Input-injection (v2) < additive-residual (coupling check).** Same enrichment (50/50), but:
  - coupling check (additive OUTPUT residual, frozen predictor): present clearly more upward than gap,
    **60% per-case coherent** — the field gated the bounce.
  - v2 (occupancy INPUT injection + joint fine-tune): **39% / incoherent, 48% ghost** — worse.
- **This was flagged before the build:** the v1 failure was the **data balance, not the additive residual**
  (the coupling check proved the residual flips correct under enrichment). The spec nonetheless bet on
  replacing the residual with input-conditioning; that bet **underperformed the residual.**

## What the evidence now says the recipe is
1. **Use the additive output residual (it worked: 60%), not input injection.** Joint input-conditioning is
   empirically worse here — the predictor doesn't learn to consume injected occupancy under a light fine-tune.
2. **Balance the enrichment, don't just up-weight collisions.** v2's 50/50 (collision-vs-everything)
   over-taught bouncing → 48% ghost. The balance must include **gap-passthrough events** (descending ball
   through an empty brick cell, NO bounce) so the model learns bounce-on-present AND passthrough-on-gap.
3. **Add an explicit occupancy-gating loss** (the counterfactual as training, not just eval): penalize
   bouncing on empty cells (the gate-3 metric as a loss) and reward bouncing on present cells — directly
   train the present-vs-gap separation rather than hoping the align loss induces it.

The 0.89 bar remains the target; the path is residual + balanced-enrichment + gating-loss, pushing the
coupling-check's 60% toward 0.89 with the ghost-rate gated down in training, not just measured after.

## Recorded as a transferable result (rare causal events)
Learning a rare causal interaction (2.8% collisions) against an occupancy-averaged prior is a balance:
under-weight → wrong sign (v1); over-weight → ghost-bounces (v2 gate 3); and the *coupling form matters* —
an additive output residual learns the gating better than input-injection under light joint fine-tuning.
The working band needs balanced enrichment + an explicit gating loss, not heavier single-sided reweighting.

## Artifacts
`jepa/g2b_v2.py`; `jepa/g2b_v2.pt`; `results/g2b_v2_train.txt`, `results/g2b_v2_eval.txt`. Core preserved
(gate 1). Do NOT proceed to G3b — gate 4 not reached (gates 2/3 fail upstream).
