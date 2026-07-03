# Phase 2 — status

Objective: **generalization**. Prove the frozen Phase-1 entity-JEPA recipe (`phase1/jepa`, FROZEN as source)
learns a *second* game's dynamics with ~0 core changes. Game #2 = **Pong** (new-axis stressor + a tracking
opponent — the one genuinely new structural demand).

## Part A — unified multi-game engine  ✅ DONE (gate-independent)
One game-agnostic engine; a game is a plug-in behind `GameCore`. Built + verified:
- `sim/core.py` — `GameCore` ABC, `Entity` dataclass, actions `NOOP/FIRE/DOWN/UP` (slot-compatible with
  Breakout's `NOOP/FIRE/RIGHT/LEFT`; per-game MEANING differs — the deliberate new-axis test), generic
  `info()` schema `{entities, field|None, score, lives, done, width, height, events}`.
- `sim/pong.py` — `PongCore`/`PongConfig`. Vertical effector paddle, vertical "english", swept collision,
  tracking opponent (capped < ball so it's beatable), seeded serve, scoring. `field=None`.
- `sim/breakout.py` — `BreakoutCore_Adapter`: wraps Phase-1's FROZEN `BreakoutCore` into the schema
  (ball/paddle entities + bricks→`field` grid + `field_geom`). Zero Phase-1 physics changes.
- `sim/render.py` — ONE game-agnostic `Renderer`: draws whatever entities `info()` lists (+ optional field
  grid) to 84×84 grayscale (+RGB). Entities at the model's exact values (ball 255, paddle 200).
- `sim/data.py` — game-agnostic episode recording (seed+actions→replay) + transition dataset with
  privileged entity-state targets (eval-only). Game-agnostic `random`/`tracking` policies.
- `play.py` — game-select front screen → dispatches to the shared engine; `--smoke` headless self-test.
- `tests/test_sim.py` — **the replay gate for EVERY registered game** (seed+actions → bitwise-identical
  frames; seed matters) + schema conformance + Pong physics. **PASS** for `['pong','breakout']`.

Verified: both games deterministic + seed-sensitive; Pong renders (2 vertical paddles + ball, bounces +
scores); Breakout renders through the SAME renderer (brick field + ball + paddle); data gen yields
`obs (N,1,84,84)`, `true_entities (N,E,5)`, sensible rewards (breakout-tracking +, pong-random −).

### Honest note (carried to Part B)
The shared renderer draws the field as **uniform-value occupancy** (one gray), not Phase-1's per-row brick
palette. Faithful for Pong (no field) and for field geometry/dynamics; **not pixel-identical** to Phase-1's
colored bricks. Only matters for the *held* Part-B Breakout-through-unified-engine path (there: reuse
Phase-1's native brick render or retrain). Arguably more aligned with de-scaffolding (color was an
appearance prior). Pong — the actual Part-B subject — has no field, so the port question stays clean.

## Part B — the portability test  ✅ ALL FOUR GATES PASS (2026-06-14)
The frozen architecture+recipe learns Pong with ZERO game-specific model/training code (only capacity numbers
+ recipe-standard weights + game-general seed & action→discovered-effector routing). `portability/`:
- **G-seed** ✓ effector-detect 100% (no axis assumption), slot↔entity 100% stable, paddle 0.5/ball 3.5/opp 3.8px.
- **G-bind** ✓ paddle R²1.000 · ball 0.974 · opponent 0.889 (mean 0.954), slot-std healthy.
- **G-pred** ✓ (slot-space) paddle 0.30×CV (effector beaten 3×), opponent 0.94×CV (tracking modeled — the new
  structural demand), ball ties on coasting but beats CV at bounces (0.78×). Position decode is readout-limited
  = Phase-1's slot-precision/rollout ceiling, which PORTS (honest cross-game finding).
- **G-field** ✓ gated coupling inert by construction on the fieldless game (‖corr‖=0).
Two honest catches fixed: scale-collapse (recipe weights) and action-broadcast swamping the effector
(→ action→discovered-effector). Architecture verified FROZEN/intact. See `portability/{LEDGER,PORTABILITY_REPORT}.md`.

## Part B (historical) — the portability test  (was held; now done)
Train the recipe on Pong (architecture+recipe port, NOT the checkpoint), score: seed identity incl. the
opponent, binding at 3 entities, predictor-beats-CV + opponent modeling, gated coupling **INERT** on Pong
(functional metric, since `field=None`). **Gated on the Phase-1 rung-2 close-out** (see below) — Part B is
deferred until that's done, per the standing discipline (don't bank a rung on an un-closed prerequisite).

## Rung-2 close-out (Phase 1) — PENDING, gates Part B
De-privilege the initial field from pixels + audit clean; closed-loop clearing-rate; BFO residual receipt;
then declare rung 2 DONE + `GEN3_ROUTING_REPORT.md`. Entangled with the deferred carried-residual/write +
slot-precision ceiling (flagged in `phase1/conclusion/ARTIFACTS_INDEX.md`).

## PHASE 2 CLOSED — adopt complete (2026-06-15)
The configurable seed is now wired through the WHOLE deployed path (not just the experiment harness):
`recipe_pong` (training), `g_seed/g_bind/g_pred/g_field` (gates), `bfo_pong`, `viz` all use
`SeedCandidates(mode)` — **base SEED_MODE=C2** (configurable; C1 software fallback). Only the historical C0
precursor (`decorrelation_check.cheap_check`) keeps `EntitySeed`.
- **Canonical production model retrained** with the C2 seed (4000 steps) → `portability/entity_jepa_pong.pt`.
- **Gate suite on the production C2 model**: G-seed effector 100% / opponent **0.4px** (vs EntitySeed 3.8px);
  **G-bind SEPARATION GATE PASS** — ball +0.829 / paddle +0.724 / opponent +0.717 (decorrelated, the
  authoritative status; diagonal labeled confound-prone); G-pred paddle beats CV 0.26× (ball/opponent tie CV
  = the documented CV-tracks-seed-quality effect); G-field INERT.
- Separation gate is a STANDARD section of `g_bind` + the BFO scorecard. Artifacts regenerated from the
  production model: `results/pong_rollout.gif`, `portability/BFO_SCORECARD_PONG.md` (3/3 SEPARATED).
- Phase 1 confirmed closed (rung-2 DONE: clearing 12.1 = baseline, audit clean). → Phases 1 & 2 complete;
  Phase 3 (Combat) may now build on the adopted seed + standard separation gate.
