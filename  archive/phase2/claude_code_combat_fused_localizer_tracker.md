# Claude Code — Combat, build 1: fused localizer + real tracker → the binding/separation milestone

## Why
The binding/separation gate (currently ENTANGLED) needs only **localization + correspondence** — NOT
agency. So we build to that milestone first and leave the hardest blocker (rotation-SNR effector ID) for
last. Two parts, each fixing measured failures:
- **Fused localizer** — motion-coherence localizes movers in clutter (Stage-0: 0.38× patch) but is blind
  to still objects and so regressed the CLOSED games (Pong paddle 0.2→2.9px). Appearance (C1) handles
  still objects but is clutter-fragile. Neither alone works → **fuse them** (magno/parvo, i.e. C0⊕C1).
- **Real tracker** — the first-cut tracker degraded 3→11.8px and 68% of crossings merged. A proper
  multi-object tracker fixes correspondence, **is the variable-count mechanism** (spawn/kill = slot
  de/allocation), and later raises agency SNR (action-correlation over a stable track ≫ per-frame).

Cheap prechecks (localization + tracker metrics) gate the expensive binder retrain; the separation gate
is the milestone. **No agency in this run.**

## Part 1 — Fused localizer (adaptive C0 motion-coherence ⊕ C1 structural, per entity per frame)
Per entity per frame, select the read by **local motion energy** (game-general signal, the only new knob):
- **moving** (motion energy high) → the **motion-coherence mask centroid** (Stage-0 method; clutter-immune
  because static walls don't move and drop out).
- **still/slow** (motion energy low) → the **structural/appearance keypoint (C1)**, anchored at the
  tracker's predicted position (Part 2) and refined locally — a stopped object keeps its last good
  location rather than being re-detected from scratch.
Selection is on motion energy only — NO game constants, no tank/maze/value templates. The fusion must be
reused verbatim by any multi-entity game.

**No-regression (REQUIRED):** with C1 back in the loop, Pong/Breakout still/slow entities must return to
their baseline localization (paddle ~0.2px, opponent ~0.1px). Motion fusion cannot regress the closed
games. Report Pong/Breakout per-entity localization before/after.

## Part 2 — Real multi-object tracker
Replace the first-cut tracker with a proper data-association tracker:
- per-track state (position, velocity); **constant-velocity prediction** each frame.
- **gated association** of fused detections to predicted tracks (Hungarian on a motion-consistent /
  Mahalanobis cost), so identity through a **crossing** is held by velocity continuity (the track going
  left stays the left track), not nearest-neighbour.
- **spawn/kill** tracks on appearance/disappearance → this is the **variable-count** slot de/allocation
  (shells appear on FIRE, vanish on hit). Unused slots bind nothing; overflow handled by track priority.
- **persistence**: keep a track alive coasting on its motion model through brief detection loss
  (standstill, occlusion, crossing) — the Stage-0 standstill-loss (44–59%) fix.
The tracked positions ARE the seed fed to the binder; identity stability = track stability.

## Cheap prechecks (gate the binder retrain — do these BEFORE retraining)
- **Localization budget** per entity, MOVING and STILL, on Combat: seed err / conv-patch < **1×**
  (Stage-0 movers 0.38×; the still case is the new thing fusion must deliver). Distribution, not mean.
- **No-regression** on Pong/Breakout (above).
- **Tracker:** track-position error (first-cut 11.8px → back toward ~3px), **swap rate through
  crossings** (baseline 53%, Stage-0 crossing-merge 68% → down), persistence through standstill.
Only if these pass, retrain the binder and run the gate.

## The milestone — decorrelated binding/separation gate (needs Part 1+2 only)
Re-run the standard **decorrelated separation gate** with the fused+tracked seed: tank / opponent /
**shell** all SEPARATED (baseline ENTANGLED, gap ≤ 0; tank-slot decoded the opponent). Decorrelate as
specified (random enemy; shells fired in random directions). Report the full slot×entity R² matrix +
**separation gap per entity**, per-episode distribution.

## Decision (pre-registered)
- **PASS** — localization < 1× (moving & still), closed games not regressed, swap/persistence fixed, AND
  separation gap clearly positive for all entities ⇒ **Combat binds**. Proceed (separate run) to agency:
  track-level action→(translation, curl), curl sampled off-centre at best flow SNR.
- **FAIL, localized:** localization fine but separation still fails ⇒ residual is the tracker/correspondence
  (report which entity, which case). Still-object localization fails ⇒ the fusion *selection* is wrong
  (motion-energy threshold), not the channels. Name the residual; do not paper over it.

## Do NOT
- No agency / effector ID in this run — not needed for binding; keep it for the next build.
- No game-specific masking or templates; motion-energy selection is the only new knob and must be
  game-general (Space-Invaders-unchanged test in the ledger).
- Per-entity distributions + decorrelated separation, never pooled means.
- Architecture FROZEN — phase-1 regression if `models.py` is touched. Cheap prechecks before the binder
  retrain.

## Persist
`results/combat_fused_localizer.npz` (per-entity localization moving/still, Pong/Breakout regression),
`results/combat_tracker.npz` (track error, swap-through-crossing, persistence), `results/combat_gbind_fused.npz`
(slot×entity R², separation gap per entity, vs the entangled baseline). Update `SEED_ROBUSTNESS_REPORT.md`,
`LEDGER.md` (fusion row + tracker row + "tracker = variable-count" with the Space-Invaders-unchanged
test), `PHASE3_COMBAT_PLAN.md`.

## Transferable result
A **fused motion⊕appearance localizer** (magno/parvo, selected per entity by motion energy — clutter-
immune for movers, appearance-anchored for still objects) feeding a **real multi-object tracker** (which
is simultaneously the correspondence engine AND the variable-count slot-allocator) that takes Combat from
ENTANGLED to BOUND — all game-general, reused unchanged by any multi-entity game. Agency (rotation-SNR)
remains, but on easy mode: track-level action-correlation, the next build.
