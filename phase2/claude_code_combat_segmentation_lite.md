# Claude Code — Segmentation-lite: motion-coherence object support, precheck-gated (the master lever)

## Why
Three independent Combat probes converge on ONE root cause: the keypoint isn't on the tank (10–14px
error > the 8px conv-patch budget) in maze clutter. Binding entangles, identity swaps (53% ≈ chance), and
agency action→curl collapses 0.125 (true-centred) → 0.042 (seed keypoint) — all the same miss. Two
appearance-based fixes are already refuted: intensity-**centroid** (static walls poison the window; can't
mask by pixel value — game-specific) and **window-widening** (R-sweep: dilutes the curl with background +
the other tank). So the localizer must find the object **without appearance/clutter sensitivity**.

The lever that dodges clutter is **motion coherence**: group pixels that move together (common fate; the
Gestalt / MT motion-segmentation primitive). Static walls don't move, so they fall out — exactly the
clutter that beat intensity-centroid. It's game-agnostic (motion is world-structure, not game knowledge),
reuses the flow field already computed, and the object support it yields feeds the other two blockers for
free (shape/extent for correspondence; more samples for the curl estimate). Its one weakness — a tank
that **stops** moving (the Pong still-opponent failure) — needs a persistence/tracking memory, already
flagged in `LEDGER.md` as the next seed-robustness item.

## Stage 0 — CHEAP PRECHECK (gates the whole build; do this first, alone)
Do NOT build the front-end yet. First measure whether motion-grouping can even localize in this clutter:
1. From the local flow field, group co-moving pixels into object proposals (coherent-motion regions);
   localize each entity at its **moving-region centroid**.
2. **Budget gate:** seed err / conv-patch per tank — must reach **< 1×** (the budget intensity-centroid
   and EMA missed at 1.25–1.86×). Report per tank, distribution not mean.
3. **Controls:**
   - **Standstill:** a stationary tank — motion grouping loses a stopped object; measure how badly (this
     sizes the persistence requirement, it is not yet a fail).
   - **Crossing:** two tanks passing close — does common-fate grouping merge them into one blob? (the
     correspondence stress case.)
4. **Stage-0 decision (pre-committed):**
   - Motion-grouping localizes a *moving* tank **< 1× patch** ⇒ the lever clears the clutter → build
     Stage 1.
   - It can't get under budget even while moving ⇒ the tank scale is below the motion-segmentation
     resolution floor in this clutter; localize that and STOP — do not build the front-end blind.

## Stage 1 — the front-end (ONLY if Stage 0 passes)
1. **Motion-coherence object proposals** as the seed's localizer (replaces single-point salience for the
   movers), centroid on the moving region.
2. **Persistence memory** to hold an object through standstill: a tracked object keeps its slot when it
   stops moving (identity by continuity over object support, not single-point nearest-neighbour). Keep it
   game-general — "a thing that was moving and is now still is the same thing," no tank/maze specifics.

## Convergence test (the headline claim — measure all three against their seed-limited baselines)
The one-root-cause model predicts fixing localization lifts ALL THREE at once. Report each vs its banked
baseline; if localization improves but the three do not follow, the model is wrong — say so.
- **Localization:** seed err / patch (baseline tank 1.25× / opp 1.72× raw; budget < 1×).
- **Binding:** the decorrelated **separation gate** (baseline ENTANGLED, gap ≤ 0) → tank / opponent / shell
  separated?
- **Identity:** slot↔tank **swap rate** (baseline 53%) → down?
- **Agency:** **action→curl R²** (baseline 0.042 at the bad keypoint; ceiling 0.125 true-centred) →
  recovers toward 0.125 now the read is on the tank? Re-pose stays action→(translation, curl).

## No-regression gate (REQUIRED)
The motion-coherence localizer must still localize **Pong/Breakout** entities at least as well as the
current seed (those games are CLOSED — do not regress them). The motion channel already exists; this adds
grouping + persistence and must not degrade the clean-background cases. Report Pong/Breakout per-entity
localization before/after.

## Do NOT
- No appearance / pixel-value segmentation (clutter-fragile and game-specific) — motion coherence +
  persistence only.
- No tank / maze / barrel templates; the front-end is generic ("group what moves together, hold what
  stopped"), reused verbatim by Space Invaders.
- Stage 0 gates Stage 1 — do not build the front-end before the precheck clears the budget.
- Don't touch the binder / recipe / predictor core; this is the seed/front-end stage. Architecture FROZEN.
- Per-entity distributions, decorrelated separation, the standstill + crossing controls — not pooled means.

## Persist
`results/combat_segmentation_precheck.npz` (Stage 0): motion-grouped seed err / patch per tank, standstill
loss, crossing-merge rate. `results/combat_segmentation_gates.npz` (Stage 1): the four convergence
metrics (localization / binding-separation / swap / action→curl) vs baselines, Pong/Breakout regression,
persistence behavior. Update `SEED_ROBUSTNESS_REPORT.md`, `LEDGER.md` (front-end row + the
Space-Invaders-unchanged test), `PHASE3_COMBAT_PLAN.md`.

## Transferable result
A **motion-coherence object front-end** — common-fate grouping (clutter-immune because it localizes by
what moves, not what's bright) plus a persistence memory for stopped objects — that, if the convergence
holds, lifts Combat's binding, identity, and agency together because they share the localization root
cause. Game-agnostic and reused unchanged by Space Invaders. Or a clean localization that motion
segmentation is below the clutter/scale floor at 5px — banked with the evidence, and Space Invaders
becomes the cleaner path to the N=3 generalization result.
