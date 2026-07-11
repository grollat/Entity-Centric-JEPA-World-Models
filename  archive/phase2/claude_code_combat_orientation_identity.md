# Claude Code — Combat build-2: orientation-based agency-identity, decisive test = crossing survival

## Why
The rotation-observability precheck returned verdict (i): per-track **shape-moment Δθ** (game-general,
raw-pixel) recovers rotation at the model's own 5px input — anisotropy 86%, Δθ↔rotate-action +0.55, M4
separation +0.49. This **overturns** the earlier "agency SNR-limited at 5px" (it was curl-limited;
shape-Δθ beats flow-curl ~7×). So identity is an **architecture problem, not a sensor wall**: rotation was
being discarded, not missing.

The fix this build tests: for two identical tanks (player + enemy), a **per-track Δθ↔action agency
descriptor** anchors the player (the track whose orientation changes when *I* act); for n=2 the enemy is
then "the other one." This is the in-thesis way to maintain/re-assign identity through a crossing — the
binding/separation gate's blocker. Same general agency mechanism as Pong/Breakout, now
action→(translation, **rotation**), rotation read by pixel shape-moment Δθ (NOT flow-curl, NOT conv
features — both measured dead for orientation).

## Stage 0 — DONE (foveation sweep, 2026-06-17)
Mixed-play Δθ↔action collapsed to **+0.21** at native 5px (the orientation window slides over the maze;
changing wall cells ≫ a 5px tank dominate the axis). The resolution×estimator sweep resolved it:
**motion-mask** (isolate the tank by what moves) **+ 2× foveation** (~10px, native crop) **+ moments** →
**+0.55, rotation 11.5° vs control 2.0° (~6× clean separation)**. No native-5px estimator clears;
barrel-vector and temporal-stack were swept and are **dead**; 2.5×/3× don't improve on 2×. So Stage-1 builds
with **2× foveated, motion-masked, moments Δθ**. (Decision A, evidence-based.)

## Stage 1 — the orientation-based agency-identity mechanism (only if Stage 0 holds)
1. **Orientation channel** (a separate pixels-only **active-vision** channel — never touches the 84×84
   binder; conv features are dead for θ): per track, per frame, **foveate a ~10px patch (2×, the measured
   knee)** at the tracked position by **cropping the NATIVE ~210×160 render — NOT upsampling 84×84** (an
   upsample adds no information; the 5px detail is already destroyed by the downsample). **Motion-mask** the
   patch (isolate the tank from walls by what moves), compute the **shape-moment principal axis**, and take
   **Δθ** (frame-difference — absolute θ is clutter-noisy; Δθ cancels static clutter). Estimator is
   **moments** (barrel-vector/temporal swept and dead). Foveation is game-general (foveate any tracked
   object, any game); 2× is the minimum (2.5×/3× don't improve).
2. **Per-track agency descriptor:** windowed correlation of the track's Δθ with the action stream (N≈15) —
   high on the player, ~0 on the enemy. Generalizes the effector detector: action→(translation, Δθ); it
   must **reduce to action→translation where rotation is absent** (Pong/Breakout unaffected — required, see
   No-regression).
3. **Identity through crossing:** layer the descriptor onto the tracker as a re-ID cue **at crossing-exit**
   — when two merged tracks split, assign the player label to the exiting track whose pre-crossing Δθ
   history matches the action stream; the other gets enemy. (Motion-continuity association unchanged
   elsewhere; the descriptor only arbitrates the ambiguous exit.)

## The decisive test — identity survival through REAL two-tank crossings
- Generate two-tank episodes with genuine crossings. **Enemy = decorrelated (random-rotating)** for the
  clean number; then the **tracking enemy** as the harder realistic case (a tracking enemy's rotation is
  indirectly correlated with player actions — the Pong opponent-tracking confound — so it must be the
  second, not the primary, measurement).
- **Re-assignment accuracy at crossing-exit**, reported as a **distribution over crossings** (not pooled),
  and **as a function of inter-crossing interval / window N** (the descriptor needs enough un-merged frames
  to stabilize — if crossings outpace N, the anchor can't form; report that floor).
- **The gate that matters: the decorrelated binding/separation gate** — tank AND opponent separation gaps
  **both clearly positive** (build-1 was tank +0.13 marginal / opponent −0.09 entangled; this must beat
  that decisively), per-episode distribution. Swap-through-crossing (build-1 floor 35%) → report the new
  rate.

## No-regression (REQUIRED — generality)
action→(translation, Δθ) must be a **strict generalization**: on Pong/Breakout (no meaningful rotation)
the effector detector still hits 100% — the Δθ term contributes ~0 and must not degrade the
translation-only games. A zero-variance/again-style guard on a flat-Δθ channel (as the agency build used)
keeps it clean. Report Pong/Breakout effector-hit before/after.

## Do NOT
- No orientation/state from the sim as input — eval-only truth for scoring.
- Orientation from **pixels** only (conv/φ1 dead); **Δθ** not absolute θ; no tank/barrel/value template —
  the shape-moment axis is the generic anisotropic-object read, reused by any game.
- Don't depend on the finer-resolution source (5px suffices); if used, it's foveation — make it explicit.
- Crossing number must be a **per-crossing distribution** + the decorrelated separation gate, never a
  pooled proxy (the banked lesson: validate the exact quantity the consumer eats — here, identity at the
  crossing exit, not an averaged correlation).
- Stage 0 gates Stage 1; don't build the crossing mechanism if Δθ↔action doesn't survive mixed play.

## Persist
`results/combat_orientation_agency.npz`: Stage-0 mixed-play Δθ↔action vs solo baseline; per-track Δθ and
descriptor; crossing re-assignment accuracy distribution (decorrelated AND tracking enemy) vs inter-
crossing interval; the decorrelated separation gaps (tank/opponent) vs build-1; swap rate; Pong/Breakout
no-reg. Update `SEED_ROBUSTNESS_REPORT.md`, `LEDGER.md` (orientation-agency row + Space-Invaders-unchanged
test), `PHASE3_COMBAT_PLAN.md`, `COMBAT_ROTATION_OBSERVABILITY_REPORT.md` (link the build).

## Transferable result
Either **Combat binds** — an orientation-based agency descriptor (pixel shape-moment Δθ ↔ action) anchors
the player and re-assigns identity through real crossings, taking the decorrelated separation gate from
entangled to separated, with Pong/Breakout untouched — closing the identical-object identity blocker
**in-thesis** (no per-game code; the same action→(translation, rotation) mechanism). Or a clean
localization: identity survives the descriptor in isolation but fails at real crossing dynamics (re-assign
floor vs crossing rate), which names crossing frequency, not observability, as the residual — banked with
the per-crossing distribution that says so.
