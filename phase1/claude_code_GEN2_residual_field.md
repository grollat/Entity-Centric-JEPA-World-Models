# Claude Code — GEN2 (rung 2): the field as the residual scene, not a grid

> Supersedes `claude_code_GEN2_field_from_pixels.md` (that draft regressed to discovering a GRID —
> i.e. it re-encoded the Breakout lattice as the output type). This version represents the
> non-entity mutable state **generically** and never represents a grid in the model.

## The reframe (why this, decided 2026-06-12)
The brick "field" is just **the mutable environment state that the entity slots don't explain** —
in Breakout the bricks, in another game whatever repeated/background state changes. The capability
we actually want from the predictor is the **bidirectional coupling**:
- entity → environment (ball erases a brick), and
- environment → entity (a present brick reverses the ball).

This is the standing bottleneck in disguise: the BFO scorecard says occurrents are *readable, not
enacted* — the predictor sees the event but doesn't simulate the state change. G2b built both halves
(occupancy→bounce; mutable-occupancy head R²0.98) but **wired to a hand grid + region-masked
injection**. Rung 2's job: run that coupling on a **generic residual field**, no grid, no brick
assumption.

**Definition (the model side, fully game-agnostic):** `field = the dense spatial residual of the
encoder feature map after the entity slots are explained away`. It assumes no lattice, no "bricks,"
no counts. It is **self-supervised by construction** (defined by subtraction/masking, not a label) —
which also advances rung 4 (no true-grid needed to *define* the field).

Cardinality note (the earned result we are NOT undoing): ~48 bricks cannot be bound one-slot-each
(2 spare slots; slots tile space). So this stays a **dense field**, never an object inventory. Do
NOT segment the residual into per-object instances — that re-imports the individuation "field-not-slots"
rejected. Segment ONLY to bound the field's support, and only if Stage 0 shows it's needed.

## DISCIPLINE (same hard rules as GEN1c)
- No pixel-VALUE / color / threshold constants; no region constants; no `core.bricks`/true state on
  any train-or-inference path. True grid appears ONLY inside eval/gate functions as a **yardstick**
  (allowed — like every BFO probe; probing *against* the grid does not put a grid in the model).
- Frozen binder/predictor/english unless a stage explicitly trains the small new coupling head.
- Cheap precheck gates the expensive build (Stage 0). A negative is a finding, not a bug — STOP and
  report, do not fall back to the hand grid.

---

## STAGE 0 — the dissociation gate (cheap, no coupling training; gate EVERYTHING)
Build the residual field on the FROZEN encoder + the pixels-only entity keypoints (`TransporterSeed`),
two construction variants, and decide whether bricks survive the entity removal **without** the
spatial-partition shortcut faking a pass.

**Construction variants:**
- **(M) keypoint-mask:** zero the encoder feature neighborhoods around the ball+paddle keypoints.
  Appearance-free, no new trained part. Default.
- **(S) subtraction:** `residual = feats − decode_from_slots(ball,paddle)` using the existing
  spatial-broadcast decoder lineage. Cleaner but the decoder can hallucinate/leak — watch it.

**10-minute pre-probe (before any fitting):** feature-energy map of the residual — must be HIGH where
bricks are, LOW where the entities were. If not visible, stop; the removal didn't work.

**The gate = a DOUBLE DISSOCIATION (two linear/logistic probes, frozen residual):**
1. **Bricks survive** — probe residual → per-cell occupancy, scored as **present-vs-empty
   discrimination at the SAME location** (occupied cell vs empty cell), NOT "is there structure."
   This kills the partition shortcut (a spatial map decodes a spatial grid for free).
2. **Entities removed** — probe residual → ball & paddle position; must **drop sharply** vs the same
   probe on the FULL (non-residualized) features. Confirms entity-specific removal, not global
   attenuation.

**Baselines (calibrated against existing numbers):**
- base-model slots decode brick occupancy at **bal-acc 0.56** (chance 0.50) — the floor; the residual
  must clear it decisively.
- full encoder features = brick-presence ceiling; random channel = floor.
- the explicit-field combined model (brick ENCODED+USED) = aspirational upper bar.

**Pre-registered decision:**
- PASS = residual present-vs-empty discrimination **≥ 0.75 bal-acc** (≫ 0.56 floor) AND ball/paddle
  decode drops to **≤ half** its full-feature value. Pick the variant (M vs S) that passes cleaner
  (expect M). → proceed to Stage 1.
- FAIL (bricks don't survive) → the residual doesn't carry the non-entity state; STOP, report
  ("scene-minus-entities does not surface the mutable field by this construction"). Do NOT add the
  hand grid back.
- PARTIAL (bricks survive but only with a support mask) → note that segmentation-for-support is
  needed; carry the minimal support delineation into Stage 1, still no per-object inventory.
Artifacts: `results/gen2_stage0_dissociation.npz`, energy-map PNG.

## STAGE 1 — `ResidualField` module (`jepa/residual_field.py`), pixels-only
- Produces the dense residual channel (chosen variant) from the frozen feature map + keypoints, plus a
  **local positional read**: the entity slot queries the residual in its own spatial neighborhood
  (continuous-position read — reuse the rung-1 calibration for coords; replaces the hand grid_sample
  with the discovered/continuous version). NO row/col indexing, NO region mask.
- Carries the residual as **mutable rollout state** (the existing mutable-update idea, now on the
  residual channel instead of the grid).
- **Fork the Stage-1 readout (Stage-0 informs which):**
  - **dense** — predictor reads the raw residual channel via the positional query (most general;
    "what changed" is implicit). Preferred.
  - **occupancy-readout fallback** — a thin scalar-per-location head off the residual (one structural
    assumption: presence/absence), matching the existing mutable-occupancy machinery; easier to gate.
  Use dense unless Stage 0 shows the predictor can't read the raw residual.

## STAGE 2 — learn the coupling (this folds in rung 3)
Train ONLY a small entity↔field coupling head (predictor + frozen core otherwise), on decorrelated
sparse data, so the predictor reads the residual locally and updates it:
- **environment → entity:** present-residual reverses/deflects the ball (the bounce);
- **entity → environment:** the ball's passage updates the residual (the break), carried in rollout.
- **Learned routing (rung 3):** which entity queries the field is **learned** (attention from entity
  slots → residual neighborhood), not wired to BALL_SLOT. Measure that the largest coupling lands on
  the ball slot by **argmax over slots**, not by assumption (the focus-v1 failure was mis-routing to
  paddle — watch for it).
**Pre-registered gates vs the hand-grid v2.1 reference:**
- present-bounce ≥ 0.75 (ref 0.79); ghost ≤ 0.06 (ref 0.044);
- gate-4 rollout bounce err ≤ 13px (ref 11.9), field-causal divergence > err;
- coupling routes to the ball slot (argmax), no region mask anywhere;
- mutable update: hit-cell-equivalent localization R² ≥ 0.95 (ref 0.98) off the residual.
**Fail triage (pre-committed):** routing mis-emerges (paddle) → the focus-v2 speed-σ + anchored-center
read (`claude_code_focus_v2_speed_sigma.md`) is the intended fix — pull it in here rather than tuning.
Coupling can't reverse → residual lacks the local signal the bounce needs → back to Stage 0 construction.

## STAGE 3 — closed loop + de-privilege the initial field
`g3b_winsweep` (deployed loop): initial field now built by `ResidualField` from pixels, NOT
`core.bricks`. Mutable rollout unchanged. Bar: clearing **10–14 bricks/1k ticks**; GIF
`results/gen2_winsweep_residual.gif`.
- Re-run `jepa/audit_feeds.py`: the deployed INFERENCE column must now also be clean of the
  `# RUNG-2` initial-occupancy reads. The `L_occ` true-grid **target** may remain, marked
  `# RUNG-4 train-only` — confirm the inference field is pixels-derived. Save before/after
  `results/privileged_feeds.txt`.

## STAGE 4 — receipts + banking (only if Stages 0–3 pass)
- BFO scorecard on the residual-field model → `results/bfo_scorecard_breakout_residual.{md,json}`;
  brick continuant must stay ENCODED+USED (field-ablation Δdynamics) with NO hand grid.
- Declare rung 2 DONE in STATUS.md (quote the Stage-0 dissociation numbers + the coupling gate table).
  `GEN2_RESIDUAL_FIELD_REPORT.md` (house style: verdict / mechanism / banked vs not / artifacts).
  RESEARCH_LOG one entry + lesson ("the field is the explained-away residual, dense not segmented;
  grid was never the representation"). Update `architecture.html` data objects: brick block drops the
  "grid hardcoded" + "region mask" scaffold notes and the focus ✗ if routing emerged; ledger:
  initial-occupancy row → FIXED, keep L_occ as the rung-4 NOTED row.
- Honest caveats to bank: field discovery needs the in-window stable-structure pass (a few warmup
  frames, game-agnostic, like rung-1 cold-start); rung 4 (drop the true-grid L_occ TARGET) remains;
  if Stage 2 used the occupancy-readout fallback, the presence/absence assumption is a noted scaffold.

## What this rung does and does NOT claim
- **DOES:** represent the non-entity mutable state as a generic dense residual (no grid/brick/region
  constants), learn the bidirectional entity↔environment coupling on it with learned routing, run the
  deployed loop with the initial field built from pixels.
- **Does NOT:** drop the `L_occ` true-grid training target (rung 4); handle entity creation/destruction
  or a field with its OWN dynamics (later games); claim cross-game until the same module, unchanged,
  produces a sensible residual field on a non-grid game (the actual generalization test).

## Generalization check (the real test, cheap version)
Add a synthetic non-grid probe: scatter the static-repeated entities OFF a lattice (jittered / lanes /
clusters) and require `ResidualField`, UNCHANGED, to pass the Stage-0 dissociation on it. This is the
guard that we removed the gridness rather than re-fitting it. If it can't, rung 2 is Breakout-shaped
and we say so.

## Artifacts
`jepa/residual_field.py` · `jepa/gen2_residual.py` (stage runner) · `results/gen2_stage0_dissociation.npz`
+ energy PNG · `results/gen2_coupling.npz` · `results/gen2_winsweep_residual.gif` ·
`results/bfo_scorecard_breakout_residual.{md,json}` · updated `results/privileged_feeds.txt` ·
`GEN2_RESIDUAL_FIELD_REPORT.md`. New training = only the small coupling head (Stage 2); everything
else frozen. Stage 0 is linear probes only.
