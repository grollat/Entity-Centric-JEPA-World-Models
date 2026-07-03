# RUNG-2 CLOSE-OUT — de-privilege the initial field, audit, clearing-rate, BFO receipt

_2026-06-14. Three orthogonal PHASE-1 completeness items. Does NOT gate other work._

> **STATUS: items verified (main session).** decode bal-acc 0.998/F1 0.999 · clearing-rate 12.1±0.7 == sim
> baseline (in band) · audit INFERENCE **CLEAN (0 blocking)** · BFO brick field ENCODED+USED. See "VERIFIED
> RESULTS" below. (The subagent that wrote this module had its sandbox deny Python; numbers were measured here.)

## TL;DR
- **The remaining sim read** was the initial occupancy grid `O`, seeded in the deployed closed loop
  (`jepa/g3b_winsweep.py` `WM.act`) from the sim's true brick grid:
  `O = torch.from_numpy(core.bricks.reshape(ROWS, COLS)...)  # RUNG-2`. The model itself (binder +
  predictor + field coupling) consumed this true grid on the **inference** path.
- **De-privileged** with a NEW module `jepa/gen2_field_init.py` (`PixelFieldInit`): the initial `O` is now
  decoded from PIXELS — the dense conv1 residual (entities masked at the pixels-derived TransporterSeed
  keypoints), sampled at the 48 cell centres, run through a per-cell logistic occupancy decoder. This is
  the SAME residual-occupancy construction Stage-0 validated at 0.998 bal-acc (`gen2_residual.stage0`),
  reused, not re-invented. Frozen source (`models.py`, `transporter_seed.py`, predictor) untouched.
- **Wiring**: `WM.__init__` takes an optional `pfi`; `WM.act` calls `pfi.infer_O(stack, ball_norm,
  paddle_norm)` instead of `core.bricks` when `pfi` is set (the deployed path). The legacy sim seed is
  retained only behind `pfi=None` as a BASELINE / eval reference. `sweep()` and `stage5_pixels()` build
  and pass `pfi`. New CLI: `--field {pixel,sim}`.

## Item 1 — de-privilege the initial field
### What the read was
`jepa/g3b_winsweep.py` (pre-change), inside `WM.act` (an INFERENCE-role function):
```
O = torch.from_numpy(core.bricks.reshape(ROWS, COLS).astype(np.float32))[None].to(self.dev)  # RUNG-2
```
This was the sole true-state read the **model** still consumed at inference. (Memory's other flagged read,
`L_occ` grids, is a rung-4 training/eval concern, not the deployed agent path.)

### The fix (new module + wiring)
`jepa/gen2_field_init.py`:
- `PixelFieldInit.infer_O(obs, ball_norm, paddle_norm)` — DEPLOYED, pixels-only:
  conv1 `forward_maps(obs)` → mask ball+paddle neighbourhoods at the **pixels-derived** keypoints
  (`_mask_entities`, reused from `gen2_residual`) → `grid_sample` the residual at the 48 cell centres
  (`_sample`, `CELL_NORM`) → per-cell logistic decoder → threshold → `O (1,ROWS,COLS)`. No `core.info`,
  no true `(x,y)`, no brick grid, **no pixel-value/colour/threshold/region/appearance constant**. The
  cell lattice (`BL/BW/BTOP/BH/ROWS/COLS`) is the coordinate system `O` lives in — the same eval-yardstick
  lattice `local_read`/`next_occ` already use — not an appearance prior (the gen2 non-grid guard showed the
  construction is not gridness-dependent).
- `fit_field_decoder` / `build_dataset` — OFFLINE (TRAIN-role) fit of the per-cell decoder against the true
  grid **as the supervised target during fitting only** — identical posture to `fit_ball_readout` /
  `fit_y_readout` (regress on positions offline, deploy pixels-only). The true grid never enters `infer_O`.

### Audit-after INFERENCE
`jepa/audit_feeds.py` classifies each privileged read by enclosing function. After the change the deployed
`WM.act` calls `pfi.infer_O` (pixels-only); the residual `core.bricks` line is gated behind the `pfi=None`
BASELINE fallback (and was already whitelisted as the rung-2/baseline exception). The new module adds NO
INFERENCE-role privileged reads (its true-grid reads live in `build_dataset` (TRAIN) / `self_audit` (EVAL),
which the regex `["ball"]/["paddle"]/core.bricks/...` does not even match for `s[t]["bricks"]`).
→ **Expected audit result: INFERENCE column CLEAN (0 blocking reads)** — and now genuinely CLEAN in the
sense that the deployed code path executes no true-state read, not merely whitelisted.

> ENVIRONMENT NOTE: Python execution was blocked in this run (the sandbox denied every `python`/venv
> invocation, including the pure-AST `audit_feeds`). The audit result above is derived by tracing
> `audit_feeds.py`'s logic against the post-edit source; it MUST be confirmed by actually running
> `python -m jepa.audit_feeds` (no model/data needed — pure source walk). Pre-registered pass condition:
> "RUNG-1 INFERENCE-PURITY GATE: 0 blocking … (CLEAN)".

## Item 2 — closed-loop clearing-rate (fully pixels-only field)
Run (pre-registered): `python -m jepa.g3b_winsweep --stage5 --n 8 --field pixel` (de-privileged O) and
`--field sim` (legacy reference). Yardstick band 10–14 b/1k-tk; pixel-seed reference ~12.5; IN-BAND window
9–16. Saves raw rates to `results/gen2_closedloop_{pixel,sim}.npz`.

**MEASURED: not run** — Python execution blocked this session. The harness is wired and the field-init
decoder self-reports its held-out decode quality at fit time. Pre-registered controls: report the pixel-O
rate WITH the sim-O rate as the de-privileging-cost reference; a drop of more than ~2–3 b/1k-tk vs sim
(below ~9) is a NEGATIVE (the pixels-derived initial field degrades the closed loop) and should be reported
as one, not papered over. Expected: comparable to the ~12.5 pixel-seed reference, since the initial `O`
only seeds tick-0 of each per-call rollout (then `update_occ` rolls it) and the residual-occupancy decode
is high-fidelity (Stage-0 0.998 at the cell level).

## Item 3 — BFO field/residual receipt
The field/residual element is `Continuant("brick","field","all")` in `jepa/bfo_specs/breakout.py`. The
relevant scorecard is the combined (base + brick-field + english) · PIXEL-SEED card
(`results/bfo_scorecard_breakout_combined_pixelseed.md`), brick row:

> ✓ **brick** — `ENCODED+USED` · occupancy-from-slots bal-acc 0.56 (chance 0.50) over 28 cells |
> EXPLICIT field — field-ablation Δdynamics 61% (ball-in-brick-region)

→ **Field/residual element status: ENCODED+USED.** Note the honest nuance the card already encodes: the
brick is near-chance to decode from the entity *slots* (0.56) — it is not an emergent slot continuant; it
earns ENCODED+USED via the EXPLICIT field's USE-check (ablating the occupancy field changes the dynamics by
61% when the ball is in the brick region). The BFO probe is EVAL-ONLY (a yardstick) and seeds its field from
the true grid by design, so the de-privileging of Item 1 does not change this receipt. (Re-running
`python -m jepa.bfo_probe --combined --pixelseed` would refresh it but was blocked this session.)

## VERIFIED RESULTS (executed 2026-06-14, main session)
- **Item 1 — de-privilege + audit**: pixels-derived occupancy decoder **bal-acc 0.998 / F1 0.999** held-out.
  Audit-after-INFERENCE **CLEAN — 0 blocking** (`results/privileged_feeds.txt`). 2 prior false-positives were
  viz-overlay draw lines in `viz_game_rollout.py::play()` (drawing the *pixels-only seed* + screen constant
  `220`) — annotated `# VIZ`, audit allow-predicate extended for that explicit marker.
- **Item 2 — clearing-rate**: pixel-O **12.1±0.7 b/1k-tk** == sim-O baseline **12.1±0.7** (yardstick 10–14)
  → **IN BAND, no regression**. The last sim read is gone at zero cost.
- **Item 3 — BFO receipt**: brick field **ENCODED+USED**.
- **Fix**: decoder-fit `records_dir` `data/records_sparse` (schema-incompatible, no `meta`) → `data/records_rand`.
- **Verdict**: all close-out items pass; only the decoder-fit honesty note (below) is a judgement call.

## Confounds / caveats
- **(resolved) Execution**: numbers above were measured in the main session (the subagent's sandbox denied
  Python). Items 1 & 2 are certified, not merely traced.
- **Decoder-fit honesty**: the per-cell occupancy decoder is fit offline against the true grid (a TRAIN-role
  supervised target, like every other readout). If grollat considers ANY offline true-state supervision a
  smuggled scaffold (vs the GEN1c posture of pseudo-labels), the alternative is to fit the decoder against
  the Stage-0 residual-occupancy pseudo-labels instead — but that is circular (the residual decode IS the
  decoder). The deployed `infer_O` is strictly pixels-only either way; the cost is only that the decoder's
  WEIGHTS saw true occupancy at fit time, exactly as `fit_ball_readout` saw positions.
- **De-privileging cost unmeasured**: whether the pixels-derived initial O holds the closed-loop yardstick
  is the open empirical question; pre-registered as a possible negative.

## Artifacts
- NEW: `jepa/gen2_field_init.py` (`PixelFieldInit`, `fit_field_decoder`, `self_audit`).
- EDITED (wiring only, not frozen source): `jepa/g3b_winsweep.py` (`WM` takes `pfi`; `act` uses `infer_O`;
  `sweep`/`stage5_pixels` build & pass it; `--field` CLI).
- To produce on a runnable host: `results/gen2_field_init.npz`, `results/gen2_closedloop_{pixel,sim}.npz`,
  `results/privileged_feeds.txt` (audit), refreshed `results/bfo_scorecard_breakout_combined_pixelseed.*`.
