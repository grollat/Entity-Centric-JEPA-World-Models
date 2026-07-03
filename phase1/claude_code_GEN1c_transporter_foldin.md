# Claude Code — GEN1c: fold the Transporter seed in + de-privilege the inference chain (close rung 1)

## Why
Rung 1 (unsupervised binding) is one run from done: the Transporter keypoints are validated
standalone (ball 3.6px corr 1.00, paddle 0.5px at-rest — `results/transporter_eval.npz`) but the
live system still consumes privileged true state. The 2026-06-12 wiring audit found exactly where:

| # | component | privileged input | when | this spec |
|---|---|---|---|---|
| 1 | `bind_cond(obs, pos)` — ALL callers (incl. `g3b_winsweep` closed loop, which reads `core.info()` EVERY tick) | true ball/paddle (x,y) | train + **inference** | **REMOVE (Stage 1–3)** |
| 2 | `fit_ball_readout` / `fit_y_readout` (Ridge slot→position; places the brick read, scores MPC, predicts crossings) | true (x,y) as regression targets | trained w/ labels, **used at inference** | **REMOVE (Stage 4)** |
| 3 | initial occupancy `O` from `core.bricks` at rollout start | true grid | inference | OUT OF SCOPE (rung 2: induce field from pixels) — flag only |
| 4 | `L_occ` target grids | true grids | train only | OUT OF SCOPE (rung 4) — flag only |
| 5 | english train-time offset (from true x's) | true (x,y) | train only (inference offset = the plan variable) | optional cheap check (Stage 4c) |
| 6 | probes, Stage-3/4 gates, BFO spec | true state | **eval only** | ALLOWED by design |

Goal of this run: after it, **nothing on the train-or-inference path consumes sim state except the
allowed eval probes** (items 3–4 stay, explicitly flagged as the next rungs). Then rung 1 is declared.

**DISCIPLINE: pixels-only means pixels-only.** No pixel-value constants, no region constants, no
true-state reads anywhere in the new code paths (the GEN1-v1 retraction is the cautionary tale).
True state appears ONLY inside gate/eval functions.

---

## STAGE 0 — mechanical audit gate (cheap, do first)
Write `jepa/audit_feeds.py`: walk `jepa/*.py` (AST or grep) for calls touching
`core.info|info\[|\["ball"\]|\["paddle"\]|core.bricks|posv|true_` and classify each hit
TRAIN / INFERENCE / EVAL-ONLY by its call site. Print the table; save `results/privileged_feeds.txt`.
This is the before/after receipt for the rung-1 claim — re-run it at the end (Stage 6); the
INFERENCE column must be empty except items 3 (initial `O`) with a `# RUNG-2` marker.

## STAGE 1 — `TransporterSeed`: pixels-only seed with identity + calibration
New module `jepa/transporter_seed.py`, consuming ONLY the frame stack:
- `kp = Transporter.keypoints(frames)` (frozen `jepa/transporter.pt`, K=6, coords in [-1,1]).
- **Identity assignment (appearance-free, pre-committed):**
  - **ball** = the keypoint whose track best matches the temporal-difference **motion-blob** track
    (the banked 1px game-agnostic primitive from `jepa/gen1_binding_v2.py`) over a short window —
    match by trajectory correlation, not proximity at one frame.
  - **paddle** = of the remaining keypoints, the one with the highest **action-responsiveness**
    (displacement correlates with the agent's own actions over the window — the effector criterion,
    same notion the BFO role probe validated at 4.2×). Tie-break: at-rest persistence.
  - Identity is assigned once per episode then maintained by **temporal continuity** (nearest-track),
    which is the already-banked game-agnostic rule. Log an `identity_stability` metric (% frames the
    assignment would flip) — if >1% the window logic is wrong, stop and report.
- **Calibration without ground truth:** map keypoint coords → the binder's position convention by
  fitting the 2-param scale/offset **against the motion-blob ball track** (pixels-only), NOT against
  true state. (The blob is in pixel coords already; this replaces the eval-only `_fit` calibration.)
- API: `seed_positions(frame_stack_seq) -> (B, 2_entities, 2)` shaped exactly like `posv`'s output,
  drop-in for `bind_cond`. Also expose per-entity confidence (softmax peakedness) for the EMA below.
- **Two configs, both pixels-only — measure, don't assume:**
  - (A) pure Transporter (ball kp + paddle kp);
  - (B) fused: ball ← motion-blob (1.0px), paddle ← Transporter (0.5px).
  - Optional knob for both: EMA temporal smoothing of the ball keypoint (game-agnostic persistence;
    NO appearance or region terms). Report raw + smoothed errors.

## STAGE 2 — Stage-3 specialization gates under the live seed
Re-run the rung-1 Stage-3 REAL gates (`jepa/gen1_binding_v2.py` machinery) with `TransporterSeed`
replacing `posv`, configs A and B (+EMA variants), on RANDOM-policy data (the paddle-tracks-ball rule):
- **Bars (pre-committed):** diagonal ball-slot R²(ball) ≥ 0.98 AND paddle-slot R²(paddle) ≥ 0.95;
  off-diagonals ≤ 0.10. (References: true-seed 1.00/1.00; free combined seed 1.00/0.95.)
- Pick the config by: passes bars, then lowest Stage-3 cost, then simplest. Pre-registered
  expectation: B ≥ A on the ball side (1.0px < 3.6px).

## STAGE 3 — Stage-4 budget under REAL seed errors (not synthetic jitter)
The existing curve (13.8 → 15.4@2px → 15.8@3px → 17.7@4px → 22.2@5px) used isotropic jitter; real
detector error is structured (correlated in time, worse near walls/occlusions). Re-run the
bounce-rollout suite seeding from the chosen config end-to-end:
- **Bar: rollout err ≤ 16.5px** (the interpolated 3.6px-jitter equivalent; config B should land
  ~14–15px). Also re-confirm the win still beats constant-velocity on ≥ 7/8 bounce geometries.
- **FAIL branch (pre-committed, in order):** (1) switch to config B if A failed; (2) add the EMA
  smoothing knob; (3) if still over, STOP — report "rung 1 blocked on ball keypoint precision",
  do NOT reach for pixel values, regions, or true state. (A failure here is a finding, not a bug.)

## STAGE 4 — de-privilege the readout chain (feed #2)
- (a) **`Rball` on pseudo-labels:** retrain `fit_ball_readout` (and `fit_y_readout`) with the
  TransporterSeed positions as regression targets instead of true state. Pixels-only end to end.
  Report readout R² vs the privileged-trained reference (expect ≈parity; positions decode at 1.00).
- (b) **No-regression suite on the swapped stack** (seed + readouts both live):
  - v2.1 brick gates: present-bounce ≥ 0.75 (ref 0.79), ghost ≤ 0.06 (ref 0.044), gate-4 bounce
    err ≤ 13px (ref 11.9) w/ field-causal divergence still > err;
  - english gate corr ≥ 0.90 (ref 0.97);
  - S0 composition: core out-of-region ‖d‖ ≈ 0 unchanged.
- (c) **English train-offset note (feed #5):** recompute the training offsets from decoded positions
  on a 200-case sample; report corr(true-offset, decoded-offset). If ≥0.99, add a one-line note that
  the privileged train conditioning is removable for free (defer the actual retrain); if lower, log it
  as a real rung-4-adjacent TODO. 30 minutes, no training.

## STAGE 5 — closed-loop + scorecard receipts
- `g3b_winsweep` with the full pixels-only stack (seed + readouts; initial `O` still true-grid,
  marked `# RUNG-2`): clearing rate within **10–14 bricks/1k ticks**; save a GIF.
- Re-run the BFO scorecard on the swapped combined model → `results/bfo_scorecard_breakout_pixelseed.{md,json}`.
  Diff vs `_combined`: ball/paddle continuants + positions must stay ENCODED+USED; expect no other change.

## STAGE 6 — banking (only if Stages 2–5 pass)
- Re-run Stage-0 audit; attach before/after `privileged_feeds.txt` to the report.
- **Declare rung 1 DONE** in `STATUS.md` (top section): seed + readouts pixels-only; identity by
  motion-match + action-responsiveness; calibration self-derived; quote the gate numbers. Keep the
  honest caveats: cold-start identity needs the episode-initial window; initial `O` and `L_occ` are
  the explicitly-flagged rung-2/4 scaffolds.
- Write `GEN1c_FOLDIN_REPORT.md` (house style: verdict / mechanism / what's banked vs not / artifacts).
- Update `architecture.html` data objects: seed block → verdict per result; ledger rows
  (“Transporter ball 3.6px” → resolved-or-measured; add the Rball row as FIXED; remove the resolved
  g3b `random`-baseline flag from STATUS while in there).
- Append the run to `RESEARCH_LOG.md` (one entry, lesson included).

## Guardrails (do NOT)
- Do NOT use pixel values, render constants, regions, or `core.*`/`info` in any non-eval path.
- Do NOT retrain the binder/predictor/field/english modules — frozen; this run swaps INPUTS only.
- Do NOT tune bars after seeing results; the bars above are the pre-registration.
- Do NOT start rung 2 (field from pixels) or rung 4 (drop L_occ) here.
- Focal-attention fork: AMENDED — after Stage 6 banking, proceed to the follow-on spec
  `claude_code_focus_v2_speed_sigma.md` (option (d): speed-modulated σ + anchored center). It depends
  on this run's TransporterSeed tracks + pseudo-label readouts; do not interleave it with Stages 0–6.
- Thin-N rule: every gate on the full held-out sets used by its reference run, never a subsample.

## Artifacts
`jepa/transporter_seed.py` · `jepa/audit_feeds.py` · `jepa/gen1c_foldin.py` (stages 2–5 runner) ·
`results/gen1c_stage3.npz`, `results/gen1c_stage4.npz`, `results/gen1c_noregression.npz`,
`results/privileged_feeds.txt`, `results/bfo_scorecard_breakout_pixelseed.{md,json}` ·
`GEN1c_FOLDIN_REPORT.md`. Estimated cost: no new training except two Ridge fits and the Transporter
forward passes; the expensive parts are the gate re-runs (~same cost as their reference runs).
