# Claude Code — Combat build-5: isolate the agency-learning floor (routing vs observability)

## Why
Build-4 put orientation in the slot state and it worked where it should: slot variance 0.001→0.20,
readout conditioned, o-readout beats CV — the model perceives orientation. But the decisive gate failed:
the action does not drive Δθ in-model (true-action 0.160 ≈ NOOP 0.161). Two *separable* causes were named
but conflated: (i) the per-step observability SNR of a 5px sprite's rotation, and (ii) the soft **66%**
belief routing, which during training paired the action with the correct slot's Δθ only ⅔ of the time.
A +0.55 *windowed* data correlation tells us nothing about the *per-step* learnable signal, and nothing
about which of (i)/(ii) is the floor. This is a cheap diagnostic to isolate them **before any game
change**. Per the standing directive we are solving Combat, not pivoting — this names the exact next lever.

## Scope
Diagnostic only. No sprite/turn-rate change yet, no new game. Reuse the build-4 pose-state model + data.
Oracle routing is **eval-only**, used to localize the floor — never a deployed mechanism.

## Method

### Step 0a — FIX THE ORIENTATION WINDOW FIRST (root cause: the support drops the barrel during translation)
Code trace: `_mask_bbox` (combat_foveation_sweep.py) defines the moment support from the **frame-diff**
connected component and returns its centroid + half-extent `Rb`; `_moments`/`_barrel_vec` then run over
that MOTION window `±Rb` (the generous `R=1.6·TANK` in `theta_seq` is used only as a search gate, not the
window). Consequence, confirmed by the GIFs: under **translation** the frame-diff is the body edges and
the thin barrel barely sweeps → it's excluded from the window → the body alone is ~square → `e≈1`,
`o=[m20−m02,2m11]≈0` → θ collapses (`|o|→0`); under **rotation** the barrel sweeps → it's in the window →
θ reads (`|o|=0.66`, decorr1 opponent). So the collapse is a **windowing bug**, not 5px / noise / low
rotation.
- **Fix (human-inspired, adaptive): object-based attention / proto-object spreading.** Separate LOCATE
  from DELIMIT, mirroring biology: motion (frame-diff) is the *exogenous transient* that **captures
  attention to the object's location** (the seed) — but it must NOT define the object's extent. From that
  seed, **spread to fill the whole figure** (object-based attention, Egly–Driver; proto-objects,
  Walther–Koch): a seeded, **contour-bounded region-grow** over appearance — include connected pixels that
  are object-like (intensity/feature-similar to the seed), **stop at strong edges / background**
  (border-ownership / figure–ground). The grown region IS the support mask. It is **adaptive by
  construction** (conforms to the object's true size and shape — a body+barrel grows an elongated mask, the
  barrel always included because it is part of the same connected figure), needs no fixed `R`, and the
  contour bound keeps it from leaking into walls/adjacent objects. θ/barrel-vec then read on the
  proto-object — a pure shape read, no rotation required. Game-general: "attend to a moving point, spread
  to fill its figure" works for any object/game.
- **Re-test BOTH estimators on the corrected window:** the sweep's "barrel-vector dead at every
  resolution" verdict is **void** — `_barrel_vec` ran on the barrel-excluding window. Barrel-vec may now be
  the best estimator (reads barrel = heading directly, full 360°, resolves the moment-axis 180° ambiguity,
  which is what action→heading agency wants). Compare moments vs barrel-vec on est-vs-true θ across
  straight AND turning phases.
- **Gate:** est-θ must track true-θ through straight phases too (no collapse) before any agency test.

### Step 0b — (only if 0a leaves residual collapse) stabilize + enrich
Persistence-hold (carry last high-`|o|` θ when confidence is low) and a turn-rich training policy remain as
secondary levers if the window fix doesn't fully restore θ during straight motion. The sprite-bump stays a
last resort (decorr1's `|o|=0.66` at 5px argues 5px is adequate once the window includes the barrel).

### Step 0 (original framing, kept for context)
Three GIFs (`combat_pose` + `decorr1/2`) localized the problem precisely: the est-θ the predictor is
trained on **collapses to ~0 whenever the entity goes straight** (player frames ~40–120 in combat_pose,
all of decorr2; `|o|→0.14/0.00`), is noisy on turns, and **jumps spuriously when snapping back from 0 at
a turn-onset** — corrupting the Δθ target exactly where the action signal lives. Crucially, the read is
**NOT resolution-floored**: in decorr1 the *opponent* reads `|o|=0.66` and est-θ tracks true-θ at the SAME
5px **because it is actively rotating**. So the collapse is rotation-conditional, not a 5px limit — a
bigger sprite is **deprioritized**. Two fixes, neither a game change:
- **(0a) Confidence-gated persistence on θ.** `|o|` is already computed; when it is low (straight phase),
  **hold the last high-confidence θ** instead of letting the read collapse to 0 (the tracker's coast logic
  applied to orientation). This stabilizes the channel and removes the spurious turn-onset Δθ jump.
- **(0b) Turn-rich training policy.** The player barely turns in these rollouts → action→Δθ examples are
  sparse. Generate training data with a **turn-frequent player policy** so the agency signal is actually
  present (the "make the signal present/necessary" recipe move).
- Gate: with (0a)+(0b), est-θ must track true-θ across BOTH straight and turning phases (no collapse,
  stable `|o|`), and the data must contain enough turn frames to learn from. A clean, turn-dense
  orientation target is the precondition for everything below.
- (Sprite bump to 12px @ 84×84 stays as a *last-resort* lever ONLY if, after 0a/0b, a per-step
  observability deficit is still shown — but decorr1's `|o|=0.66` at 5px argues against it.)

### Then — the agency-learning isolation (on the now-clean target)
1. **Per-step data ceiling.** Measure the action→Δθ correlation **per step** (NOT windowed), under
   **oracle effector routing** (the eval-only true player slot), separately on rotation frames and on all
   frames. Compare to the +0.55 windowed (build-2). This is the learnable ceiling: if the per-step
   oracle-routed correlation is itself near-zero, no predictor can learn it; if it's decent (say
   $\gtrsim 0.3$ on rotation frames), the signal is there to be learned.
2. **Oracle-routed learnability.** Retrain the pose-state predictor with **oracle routing** (action
   injected at the true effector slot, removing the 66% dilution). Re-run the build-4 gate: does
   true-action now beat NOOP on the slot-space Δθ prediction?
3. **Rotation-onset weighting (only if 2 fails despite decent per-step data).** Reweight the JEPA loss
   toward rotation-*onset* frames — where the action is *necessary* and not redundant with the model's own
   orientation extrapolation (the "make necessary" recipe idea applied to agency). Re-check the gate.

## Decision tree (pre-registered → names the next build)
- **Oracle routing makes true-action beat NOOP** ⇒ the floor was the **66% routing dilution, not
  observability**. Agency is learnable; the deployed Combat fix is a **stronger belief** (better identity /
  longer accumulation) — a tractable thread, not a wall.
- **Oracle routing doesn't help, but per-step oracle data correlation is decent, and onset-weighting helps**
  ⇒ a **training** problem (the action is redundant with extrapolation on bulk frames) — onset-weighting is
  the fix.
- **Per-step oracle data correlation ≈ 0 AND nothing learns** ⇒ a **genuine per-step observability floor**
  at 5px ⇒ the evidence-gated lever is to raise the per-step rotation signal: **bigger sprite (12px at the
  fixed 84×84)** and/or a **faster turn rate** (testbed params), then re-run. This is the only branch where
  a resolution/sprite bump is licensed — and now by proof, not assumption.

## Do NOT
- No sprite/turn-rate/game change in this diagnostic — those belong only on the observability branch above.
- Oracle routing is **eval-only**, for localization; do not ship it.
- Metric is **per-step** action→Δθ (the windowed +0.55 is what misled the earlier read) — report both
  rotation-frame and all-frame.
- Architecture FROZEN except the retrain; phase-1 regression intact (base Breakout bit-identical, as
  build-4 verified).
- Per-slot distributions; the gate is slot-space (readout-free), as in build-4.

## Persist
`results/combat_agency_floor.npz`: per-step action→Δθ (oracle-routed) on rotation vs all frames + the
windowed value; oracle-routed gate (true vs NOOP vs CV); onset-weighted gate (if run); the branch taken.
Update `SEED_ROBUSTNESS_REPORT.md`, `LEDGER.md`, `PHASE3_COMBAT_PLAN.md`, memory.

## Transferable result
A clean split of the agency-learning floor into its three candidate causes — routing dilution (fixable
belief), training redundancy (fixable loss), or genuine per-step observability (fixable only by raising
the per-step signal) — so the next Combat build is chosen by evidence rather than assumed to be an
intrinsic wall. And a banked methodological law made precise: agency-conditioning needs a high *per-step*
action→state SNR after routing, which a windowed data-correlation does not certify.
