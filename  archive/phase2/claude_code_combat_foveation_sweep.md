# Claude Code — Combat build-2 Stage-0b: resolution × estimator sweep (the A-vs-B decider)

## Why
Stage-0 found the orientation-agency descriptor collapses in realistic play: Δθ↔action +0.55 (solo
rotation-in-place) → **+0.21** (real play, 69% translation), because the moving window slides over the
maze and changing wall cells (each ≫ a 5px tank) dominate the elongation axis. The **motion-mask** (isolate
the tank by what moves) is the right fix and recovers to **+0.64 at ~12px**, but **dies at native 5px**
(rotation Δθ 15.5° ≈ translation-jitter 15.6° → no separation). So the cue needs motion-mask + finer-than-
5px = **foveation** — a real sensor commitment. Before adopting it, find the **minimum resolution AND best
estimator** that gives clean separation, and check whether **any estimator clears at native 5px** (which
would need no foveation at all). Measurement only — no crossing mechanism, no build.

## The sweep (resolution × estimator, all motion-masked)
For each cell, on realistic (mixed translation+rotation) single-tank decorrelated data, with the tank
isolated by the motion-mask:

- **Resolution factor:** 1× (native 5px), 1.5×, 2× (~10px), 2.5×, 3× (~15px) — foveated patches sampled at
  the tracked position from the finest source available.
- **Estimator:**
  - **moments-axis** (current: principal axis of the motion-masked intensity covariance; mod 180°).
  - **barrel-vector / directional extremum** (Estimator B from the precheck, NOT yet tested): direction
    from the masked centroid to the farthest-mass extremum — game-general, direction-resolved (full 360°,
    no 180° ambiguity), plausibly more robust at low resolution than a covariance axis.
  - **temporal-stack moments** (quick check): moments over a short k-frame motion-masked accumulation, to
    test whether integrating beats the per-frame 5px discretization (note: the descriptor's N15 windowing
    already integrates and did NOT rescue +0.21, so expect this to be weak — include for completeness).

## Metrics per cell (the separation, not a proxy)
1. **Rotation-vs-translation separation:** mean |Δθ| on rotation segments vs on a **translation-only
   control** (the discretization-noise floor). Clean = rotation ≫ control. This is the wall: at 5px
   moments it was 15.5° vs 15.6° (dead); 12px was 13.2° vs 1.4° (clean).
2. **Δθ↔rotate-action correlation in REALISTIC play** (per the N≈15 consumer window) — must be ≳ +0.5 to
   serve as an identity anchor.
Report both as a resolution×estimator table; mark each cell clean / marginal / dead.

## The decisive read (pre-registered → sets A vs B)
- **Some estimator is clean at 1× (native 5px)** (most likely candidate: barrel-vector) ⇒ **no foveation
  needed** — build the crossing mechanism at native resolution. Best outcome.
- **Clean only at ≤ ~2×** ⇒ adopt **foveation** (the planned active-vision rung — pixels-only, a separate
  channel that never touches the 84×84 binder, foveate any tracked object in any game; the "humans foveate
  a 5px sprite" mechanism) at the **minimum** viable factor, then build the crossing mechanism.
- **Clean only at ≥ 3×** ⇒ the 5px sprite is below the orientation floor. Do NOT adopt heavy foveation by
  reflex: the honest options are (i) the **action-history→trajectory-predictability** agency route (tag the
  controllable track by whether its *trajectory* is predictable from the action history — reads translation,
  fine at 5px, no orientation read), or (ii) **pivot to Space Invaders** for the N=3 result. Flag for the
  user.

## Do NOT
- Measurement only — no crossing mechanism, no descriptor build, no binder retrain.
- Motion-mask + pixels only; estimators must be game-general (the "directional extremum" is generic, NOT a
  barrel/tank template); eval-only ground truth for scoring.
- Report the translation-only control floor in every cell — the separation, not raw |Δθ|, is the result
  (a big |Δθ| that equals the translation floor is dead, per the 5px-moments lesson).
- Don't over-claim from solo data: the number must be on **realistic mixed play**, not rotation-in-place.

## Persist
`results/combat_foveation_sweep.npz` + `COMBAT_FOVEATION_SWEEP_REPORT.md`: the resolution×estimator table
(separation + realistic-play correlation per cell), the **minimum viable (resolution, estimator)**, and the
pre-registered A/B/deeper-route recommendation. Update `SEED_ROBUSTNESS_REPORT.md` and memory.

## Transferable result
A measured answer to "how much sensor does Combat's orientation cue need": either a native-5px estimator
(no foveation), or the minimum foveation factor (adopt the active-vision rung at that factor and build), or
evidence that the sprite is below the floor (deeper agency route or pivot) — turning the foveation
commitment from a leap into a number, and doubling as the test of whether the barrel-vector estimator beats
the moments axis at low resolution.
