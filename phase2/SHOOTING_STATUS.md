# Phase-3 Combat SHOOTING — full status with numbers (2026-06-20)

Goal: a model that can PLAY Combat — predict bullet trajectory, disappearance, hit/miss (both owners) + a simple
world-model MPC planner + a GIF. Plan: `PHASE3_SHOOTING_PLAN.md`. This file = every result with numbers.

## Why we're here (the reframe that started this)
BFO scorecard on the orientation-era model (`combat_bfo.py`): tanks modeled (position R²+0.37/+0.13, heading via
the build-7 head) but the SHELL continuant ABSENT (present AP +0.21 vs base 0.23; pos R²+0.07), opp_fire
imperceptible (AP +0.02 vs base 0.02), hits unmodeled. Root: shells are VARIABLE-COUNT, model was n_dynamic=2
(tanks only). The shooting subsystem — the actual game — was unbuilt.

## Gate-by-gate results

### GATE 0 — Data ✓ PASS
Engaged dual-aim policy + data-only aggressive-opponent config (`opp_fire_cone=0.25`, `opp_fire_every=18`;
canonical game byte-identical via default 0.35). 100 eps: PLAYER 42 hit / 884 miss (5%), OPPONENT 12 hit / 201
miss (6%), shells in 37% of frames, max 5 concurrent. Representative (use ~400-500 eps for hit positives).
`combat_shells.py`, `combat_episodes.py` (policy="aim"), `sim/combat.py` (+opp_fire_cone).

### GATE 1 — Detection ✓ PASS (blob-MOT)
- Appearance keypoints MISS shells: 24.8%→31.5% (n_dynamic 3→6). Motion frame-diff: **97.9%**. (magno/parvo)
- Retraining the appearance Transporter on engaged data made tanks WORSE (37px — keypoints chase bright 255
  shells); `transporter_combat_engaged.pt` NOT adopted.
- Flow tracker (build-1 FusedTrackerSeed) WRONG tool: shells 27.6%, 65% spurious (Farneback flow misses tiny
  shells).
- **Blob-MOT** (`combat_blob_mot.py`, purpose-built): frame-diff proposals + region-grow size-grading + CV +
  gated Hungarian + size-graded coast + spawn-confirm + motion spurious-filter. THE UNLOCK: frame-diff localizes
  the moving EDGE (lesson #8), so using the **proto-object region-grow CENTROID** for extended tanks (blob
  centroid for point-like shells) jumped TANKS **46%→84%**. Frontier: **84% tanks / 86% shells / 24% spurious**
  (no motion-filter) ↔ 79/87/19 (filter on). Residual: stationary-aiming-tank vs static-wall ambiguity. Motion-
  primary (flips Pong's still-opponent C2 default).

### GATE 2 — Variable-count binding ✓ PASS
Model-side (`models.py`, behind `variable_count` flag, phase-1 BIT-IDENTICAL): RelationalLayer key-padding mask;
predictor `present` (absent slots masked-as-key + zero increment); learned `e_∅`. Masking correctness verified
EXACTLY 0.0 (all-present=no-op, absent inert, present unaffected by absent value).
Integration (`combat_vc.py`): blob-MOT → stable id→slot assignment → positions+present → variable_count EntityJEPA,
trained engaged (1200 steps, present-var stable ~0.08, mean 3.0 movers/frame). GATE: mover POSITION R²**+0.89**
(median 24.7px); EMPTY-slot var **0.000** vs present 0.075 (e_∅ perfectly inert). The model now REPRESENTS the
variable shell population. `entity_jepa_combat_vc.pt`.

### GATE 3 — Disappearance/hit prediction ⚠ HARD BOUNDARY (probe negative)
Single-frame probe (`combat_presence.py`): disappearance ≤8 steps decodable from the bound state? AP **+0.02 vs
base 0.01** (≈chance); hits too rare to score. EXPECTED negative — disappearance is a ROLLOUT property (a shell is
far from its despawn point most frames), not single-frame. Needs the rollout presence-head + wall-field. Flagged
the precision risk → investigated next.

## THE PRECISION FINDING (reframes the frontier) — `combat_precision.py`
Decomposition of slot→position precision (the "12-31px since phase 1" blocker), pose model, 15558 reads:
```
  (1) DETECTOR    seed vs true (C2, Hungarian-matched):   21.7px
  (2) READOUT     linear-decode(ORACLE/true seed):         1.8px   ← DECISIVE
  (4) END-TO-END  linear-decode(detector seed):           60.3px
```
**The readout/binding is NOT the ceiling — a perfect seed decodes at 1.8px.** The precision loss is the DETECTOR
(perception), not the slot representation. Implications:
- The "slot-precision ceiling" blamed since phase 1 is mostly a DETECTOR problem, and the blob-MOT already gets
  shells to ~6px (precise) / tanks ~12px.
- Gate-2's 24.7px came from the variable-count binding PIPELINE + detector-seed noise, NOT a fundamental readout
  wall (the clean pose model proves 1.8px is achievable).
- So hit-prediction (shell at ~6px) is MORE viable than the 24px assumption suggested — attack the detector /
  clean the VC binding, don't rebuild the readout.

## Where we stand
- **Built & verified:** Gates 0 (data), 1 (blob-MOT detection), 2 (variable-count binding). The deferred
  variable-count MOT (LEDGER row 4/8, open since Phase 3 began) is SOLVED. New model machinery (masked attention +
  e_∅) verified + phase-1-safe. All game-general; game-specific only in data policy + planner + probes.
- **Open:** Gate 3 (rollout presence-head + wall-field), Gate 4 (hit/miss over rollouts), Gate 5 (MPC planner) +
  GIF. The precision finding says these are detector-limited, not readout-capped — a better outlook than feared.

## Reframed next lever
NOT "rebuild the readout" (it's 1.8px). Instead: (a) feed the precise blob-MOT shell positions (~6px) cleanly
through the VC binding (close the 1.8px→24px pipeline gap), then (b) the rollout presence-head can use precise
shell positions for hit/disappearance. The detector is the precision lever, and it's already most of the way.

## Files (this phase)
`combat_shells.py`, `combat_episodes.py`, `sim/combat.py`, `combat_bfo.py`, `combat_fused_seed.py`,
`combat_track_gate.py`, `combat_blob_mot.py`, `transporter_combat.py`, `combat_vc.py`, `combat_head_regression.py`
(+presence/e_∅ checks), `combat_presence.py`, `combat_precision.py`. Models: `entity_jepa_combat_vc.pt`.
Memory: `world-model-project.md`, `jepa-methodological-lessons.md`. Plan: `PHASE3_SHOOTING_PLAN.md`.
