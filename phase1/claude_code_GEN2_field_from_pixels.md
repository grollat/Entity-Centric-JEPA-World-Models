> ⚠️ SUPERSEDED (2026-06-12) by `claude_code_GEN2_residual_field.md`. This draft regressed to
> discovering a GRID (outputs BL/BW/BTOP/BH/ROWS/COLS) — i.e. it re-encodes the Breakout lattice as
> the output type, so it is not game-agnostic. Kept only for the constants inventory in "Why". Do NOT
> implement this one; use the residual-field spec.

# Claude Code — GEN2 (rung 2): discover the brick-field structure from pixels  [SUPERSEDED]

## Why
Rung 1 is banked: the entity SEED is pixels-only. But the brick FIELD is still hand-specified. The
grid geometry and region are hardcoded in `jepa/g2b_brickfield.py`:
```
BL, BW, BTOP, BH, ROWS, COLS = 8.0, 23.0, 40.0, 10.0, 6, 8   # brick-left, width, top, height, rows, cols
ball_to_grid(bx,by): gx=(bx-BL)/(BW*COLS)*2-1 ; gy=(by-BTOP)/(BH*ROWS)*2-1
in_brick_region(bx,by): the hand-drawn rectangle the injection is masked to
```
Plus two privileged feeds the audit flagged `# RUNG-2`: the **initial occupancy grid** is read from
`core.bricks` (true state) at rollout start, and `L_occ` trains the occupancy head against the **true
grid**. Rung 2's job: **discover the field's support and cell structure from pixels**, and seed the
initial occupancy **from pixels**, so a new game's repeated-static-entity layout is found, not declared.

This is the rung that makes "field-not-slots for many-and-spatial entities" — the part of the thesis
meant to generalize — actually portable. A new game has a different grid (or none); the claim is the
method *finds* it.

## Scope (what rung 2 IS and is NOT)
- **IN:** discover grid geometry (BL/BW/BTOP/BH/ROWS/COLS) + the region from pixels; build the initial
  occupancy from pixels; keep the existing local-read + mutable-rollout + injection machinery, just fed
  by the discovered grid instead of constants.
- **STILL OUT (later rungs, keep flagged):** dropping `L_occ`'s true-grid TARGET entirely → rung 4
  (self-supervised field dynamics). Rung 2 may still *train* the occupancy head against true grids
  IF that supervision is clearly marked train-only; the deployed INFERENCE path must build its grid
  from pixels. Learned entity↔field interaction (which entity queries which field) = rung 3.
- **DISCIPLINE (same as GEN1c):** no pixel-VALUE constants (brick color/threshold by magic number),
  no region constants, no `core.bricks`/true state on any train-or-inference path except an explicitly
  marked eval/gate. The GEN1-v1 retraction is the cautionary tale — "discover from pixels" must not
  quietly re-encode the renderer.

## STAGE 0 — precheck: is the field structure discoverable from pixels at all? (gate everything)
Cheap, no training. On RANDOM + sparse data, from the frame stack only:
- **Static-repeated-structure detector:** over a short window, find pixels that are (a) high-contrast
  vs local background and (b) **temporally stable** (don't move like the ball/paddle keypoints already
  identified by `TransporterSeed`). The brick layer = the stable high-structure region that is not an
  entity slot. Appearance-free: use temporal stability + spatial periodicity, NOT a color value.
- **Periodicity → cell grid:** autocorrelation / FFT of the stable-region mask along x and y gives the
  cell pitch (BW, BH) and counts (COLS, ROWS); the region bounding box gives BL/BTOP. Report the
  discovered (BL,BW,BTOP,BH,ROWS,COLS) vs the true constants (eval-only) — **median cell-center error
  and exact ROWS/COLS recovery are the precheck metrics.**
- **Decision (pre-committed):** discovered grid within ~half a cell of truth AND ROWS/COLS exact ⇒
  proceed. If periodicity isn't recoverable ⇒ STOP, report "field structure not discoverable by this
  method," do NOT fall back to constants. (A negative here is a real finding about the approach.)

## STAGE 1 — `FieldDiscovery` module (`jepa/field_discovery.py`), pixels-only
- Input: frame stack (+ the already-pixels-only entity keypoints, to *exclude* entity pixels). Output:
  `GridSpec(bl,bw,btop,bh,rows,cols)` + an **initial occupancy grid** read by sampling the
  stable-region mask per discovered cell (cell is "occupied" if its patch matches the brick texture
  signature learned in-window, NOT a color constant).
- Replace the module-level constants with `GridSpec`: `ball_to_grid`, `in_brick_region`,
  `BrickField(rows,cols)`, `local_read`, `next_occ` all take the discovered spec. Keep the SAME
  grid_sample local-read mechanism (rung-1-validated); only its parameters become discovered.
- **Self-calibration:** the discovered grid coords must align with the binder's position convention —
  reuse the GEN1c pixels-only calibration (against the motion-blob/keypoint tracks), never true state.
- Report `grid_stability`: % of episodes where discovered ROWS/COLS/pitch match the modal discovery
  (the rung-1 identity-stability analogue). >99% bar.

## STAGE 2 — no-regression with the discovered grid (frozen modules, swap the spec)
Re-run the v2.1 brick gates with `FieldDiscovery` feeding geometry + initial occupancy, everything
else frozen (binder/predictor/field/english unchanged — inputs only). **Pre-registered bars vs the
hardcoded-grid reference:**
- present-bounce ≥ 0.75 (ref 0.79); ghost ≤ 0.06 (ref 0.044);
- gate-4 rollout bounce err ≤ 13px (ref 11.9) with field-causal divergence still > err;
- initial-occupancy accuracy ≥ 0.97 cells correct vs true grid (eval-only check) — this is the feed
  being de-privileged, measure it directly.
**Fail triage (pre-committed):** grid geometry off → Stage-0/1 discovery precision, fix there, don't
touch the frozen modules. Initial-occupancy wrong but geometry right → the cell-occupied texture
signature, not the grid. Both right but bounce regresses → calibration coord mismatch.

## STAGE 3 — closed loop on the discovered field
`g3b_winsweep` (the deployed loop): initial `O` now from `FieldDiscovery` instead of `core.bricks`;
the mutable rollout still flips cells as the ball breaks them (unchanged). Bar: clearing rate stays
**10–14 bricks/1k ticks**; save `results/gen2_winsweep_discovered.gif`.

## STAGE 4 — audit + receipts + banking
- Re-run `jepa/audit_feeds.py`: the deployed INFERENCE column must now also be clean of the
  `# RUNG-2` initial-`O` reads (they become pixels-derived). `L_occ` true-grid TARGET may remain,
  marked `# RUNG-4 train-only`. Save before/after `results/privileged_feeds.txt`.
- Re-run the BFO scorecard → `results/bfo_scorecard_breakout_fielddisc.{md,json}`; the brick continuant
  must stay ENCODED+USED (field-ablation Δdynamics) under the discovered grid.
- If all gates pass: **declare rung 2 DONE** in STATUS.md (quote the discovered-vs-true grid numbers
  + the gate table), write `GEN2_FIELD_REPORT.md` (house style: verdict / mechanism / banked vs not /
  artifacts), append RESEARCH_LOG.md (one entry + lesson), update `architecture.html` data objects
  (brickread block: drop the "grid geometry hardcoded" scaffold note, flip the relevant rows; ledger:
  initial-O row → FIXED, keep L_occ as the rung-4 NOTED row).
- Honest caveats to bank: discovery needs the in-window stable-structure pass (a few warmup frames,
  game-agnostic, like the rung-1 cold-start); rung 4 (drop the true-grid L_occ target) and rung 3
  (learned entity↔field interaction) remain.

## Interaction with the focal-read fork (option d)
Rung 2 and the focus-v2 spec (`claude_code_focus_v2_speed_sigma.md`) are complementary and can land in
either order, but note: focus-v2's read is centered on the entity's pixels-derived track and sized by
speed — it does NOT need the hand region mask. So if focus-v2 lands first, rung 2 inherits an
entity-relative read and only has to discover the grid GEOMETRY + initial occupancy, not the region
mask (which focus-v2 already retired). If rung 2 lands first, focus-v2 then removes the region mask on
top of the discovered grid. Recommend stating the chosen order in whichever report lands second.

## Guardrails (do NOT)
- No pixel-value/color/threshold constants; no region constants; no `core.bricks`/true state on
  train-or-inference paths (eval/gate only, marked).
- Do NOT retrain the binder/predictor/field/english — frozen; swap the grid SOURCE only.
- Do NOT drop the `L_occ` true-grid target here (that's rung 4) — just mark it train-only and confirm
  the inference grid is pixels-derived.
- Do NOT tune bars after seeing results; the bars above are the pre-registration.
- Cheap precheck (Stage 0) gates everything — if structure isn't discoverable, STOP and report.

## Artifacts
`jepa/field_discovery.py` · `jepa/gen2_field.py` (stage runner) · `results/gen2_precheck.npz`,
`results/gen2_noregression.npz`, `results/gen2_winsweep_discovered.gif`,
`results/bfo_scorecard_breakout_fielddisc.{md,json}`, updated `results/privileged_feeds.txt` ·
`GEN2_FIELD_REPORT.md`. No new training beyond the discovery pass + the existing Ridge readouts;
the cost is the gate re-runs (~same as their references).
