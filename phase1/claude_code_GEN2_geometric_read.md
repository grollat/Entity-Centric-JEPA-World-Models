# Claude Code — GEN2 coupling fix: the 3×3 continuous residual-neighborhood read

## Why (what the diagnostic settled)
The coupling stall was **read-geometry-bound** — confirmed, not guessed:
- NOT routing (oracle hard-route to the ball slot didn't fix it), NOT a presence/absence scaffold,
  NOT a fundamental enactment wall.
- A single-point residual read can't carry bounce **direction** (one scalar has no orientation); a
  geometry-carrying 3×3 read recovers most of the gap (**0.68 → 0.74**).

Fix: replace the single-point read of the residual field with a **continuous 3×3 neighbourhood read**
at the ball's pixels-derived position — grid-free, no presence/absence assumption, no region mask.

## Scope of THIS pass (one variable at a time)
- **IN:** the 3×3 residual read + re-running the Stage-2 gate table **with a real mutable/writeability
  test**, and **cleaning the ~0.05 harness-vs-v2.1 metric gap** so the bar comparison is like-for-like.
- **OUT (deliberately, flagged):** **learned routing.** Routing stays **pinned to the ball slot**
  (`BALL_SLOT`, read at the ball position) for this pass — this is the rung-3 scaffold, intentionally
  held fixed so we change one thing at a time. When routing was left free it mis-emerged to the paddle
  (focus-v1 mode); the diagnostic pinned it on purpose. Removing it is the NEXT rung, not this one.
- **OUT:** the augmented temporal/contrast channels, the occupancy scaffold, closed-loop/de-privilege
  banking. Named as fallbacks/next steps below; do not implement here.

## DISCIPLINE
- Pixels-only on the model path; true state only inside eval/gates (yardstick). Frozen
  binder/predictor/encoder; train ONLY the small coupling MLP (zero-init, as before).
- No grid row/col indexing, no region mask, no presence/absence readout. The read is a continuous
  spatial aperture on the residual feature map.
- Pre-registered bars below; do not move them. Clean the *measurement*, not the bar.

## STAGE 1 — implement the 3×3 residual read
Replace the single-point sample with a 9-point neighbourhood, mechanically mirroring
`BrickField.local_read` but on the **residual feature map**, with **continuous pixels-derived coords**:
- **Center:** the ball's decoded/seeded position (pixels-only), in the residual map's normalized
  `[-1,1]` coords. NO `ball_to_grid_norm` constants (`BL/BW/BTOP/BH`) — those are the grid scaffold.
- **Offsets:** the fixed `(9,2)` set `{-1,0,1}²` scaled by a **read aperture** `a` (one step in
  normalized map coords). `a` is a locality hyperparameter (a kernel-size, NOT a brick-cell pitch).
  Set `a` from the residual map resolution (e.g. one feature-map cell), log its value, and justify it —
  do not snap it to brick geometry. (Forward note: `a` is exactly what speed-σ would later modulate;
  a fixed `a` now is the precursor, keep it a single named scalar.)
- **Sample:** `F.grid_sample(residual, grid, mode="bilinear", padding_mode="zeros")` → `(B, 9, C)`
  where `C` is the residual channel count. Off-map reads = 0.
- **Compactness guard:** if `9·C` is too large/noisy for the coupling MLP to learn from, insert a
  SHARED learned per-point projection `C → c_small` (e.g. c_small≤4) BEFORE stacking the 9 points —
  a learned bottleneck, NOT a hand presence scalar. Report whether it was needed.
- **Inject (routing pinned):** `corr = MLP([ball_slot, read_9pt_flat])` (zero-init last layer);
  `z1m[:, BALL_SLOT] = z1[:, BALL_SLOT] + corr`; `predictor(stack([z0, z1m]), action)`. No region mask.

## STAGE 2 — clean the harness gap, THEN gate (verdict depends on this order)
1. **Harness reconciliation FIRST.** The ~0.05 present-bounce gap vs v2.1 is partly metric/harness, not
   capability. Re-score the 3×3 model and the v2.1 hand-grid reference on the **identical** held-out
   cases + identical metric definition. Report v2.1-on-this-harness vs 3×3-on-this-harness. Only after
   this is the 0.75 bar a fair test (3×3 ~0.74 raw may be ≈ parity once measured like-for-like).
2. **Stage-2 gate table** (full held-out set, pre-registered bars):
   - **present-bounce ≥ 0.75** (v2.1 ref 0.79, re-scored on this harness);
   - **ghost ≤ 0.06** (ref 0.044);
   - **routing diagnostic (report, not gate this pass):** even with injection pinned to BALL_SLOT,
     report which slot the coupling effect would argmax to if free — a read on whether rung-3 routing
     will fight us next;
   - **mutable / writeability (REAL test, not bounce-only):** the entity→environment write. Probe C was
     confounded — do it properly: (a) confirm the occ/write head is supervised on **dense next-state**,
     not the **sparse change** (the G2b second-order trap: ~0% positives → learns nothing); (b) measure
     write localization R² (ref ~0.98) on the residual field. Report; do NOT declare the coupling done
     on the bounce alone.

## Fail / borderline triage (pre-committed)
- present-bounce clears the bar after harness reconciliation → **bounce capability banked** (routing
  still pinned — see banking caveat).
- genuinely short after a clean harness → escalate to the **augmented channels** (temporal-diff +
  spatial-contrast, compact), NOT the occupancy/presence scaffold. Report and HOLD for green-light;
  don't auto-run it.
- mutable write weak → likely the dense-vs-sparse target; if retargeting to dense next-state doesn't
  recover it, the **temporal-diff channel** is the pre-aimed fix — report and HOLD, don't implement.

## What to report back (checkpoint — HOLD before closing rung 2)
A one-screen table: harness reconciliation (v2.1 vs 3×3, same metric), present-bounce, ghost,
routing-argmax-if-free, write-localization R² (+ whether dense-target was needed). Plus the verdict:
bounce **banked / short / borderline**, and write **measured-ok / weak / unmeasured**. Rung 2 does NOT
close on this pass — closing still needs: routing removed (rung 3), the de-privilege/closed-loop stages,
and the BFO residual receipt.

## Banking caveat (must be explicit, do not let it slip)
If the bounce clears with routing **pinned to BALL_SLOT**, state plainly: rung 2's **field
representation** is de-scaffolded (residual, grid-free, no region mask), but the **routing is still
wired to the ball slot** — "which entity queries the field" is NOT yet learned. That's rung 3. "Rung 2
done" must not imply the ball-slot wiring is gone.

## Artifacts
`jepa/gen2_geometric_read.py` (or extend the residual-field module) ·
`results/gen2_3x3_gate.npz` · `results/gen2_harness_reconcile.npz` ·
`results/gen2_writeability.npz`. New training = only the small coupling MLP (+ optional shared per-point
projection); everything else frozen.
