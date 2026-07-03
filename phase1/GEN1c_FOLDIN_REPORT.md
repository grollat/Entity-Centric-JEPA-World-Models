# GEN1c — fold the pixels-only seed in: RUNG 1 DONE (seed + readouts pixels-only)

## Verdict
**Rung 1 (unsupervised binding) is DONE.** The binder seed and the slot→position readout now derive
from **pixels only**, the live `g3b_winsweep` closed loop is rewired and runs pixels-only, and both
bank gates clear: the audit-after **INFERENCE column is clean** (0 blocking seed/position reads; initial
occupancy excepted, flagged `# RUNG-2`), and the **pixel-seed BFO scorecard holds ball/paddle
continuants + positions at ENCODED+USED**. Every pre-registered gate passed: specialization R²
**1.00/1.00**, bounce-rollout budget **9.0px** (beats CV **8/8**), readout **parity 0.998=0.998**,
english offset removable for free (corr **1.000**), closed-loop clearing rate **12.6±0.5 b/1k-tk** (in
band). The only remaining sim-state reads are the initial occupancy grid (rung 2) and `L_occ` targets
(rung 4), both explicitly flagged.

## Mechanism (pixels-only, no appearance/region constants)
- **Seed = `TransporterSeed`** (`jepa/transporter_seed.py`), consuming only the frame stack:
  - **Identity, appearance-free:** paddle = the keypoint channel whose x-displacement best correlates
    with the agent's own actions (the effector criterion, BFO-validated at 4.2×); ball = the dominant
    2D-mover among the rest. **Identity is 100% stable** across episodes (ball_ch=5, paddle_ch=1) — no
    pixel values, no regions, no true state.
  - **Calibration, self-derived:** keypoint coords → binder convention via a 2-param fit against the
    motion-blob ball track (pixels-only), not true positions.
  - **Config B chosen** (ball ← motion-blob snapped to the keypoint ~3px, paddle ← Transporter kp ~3px);
    EMA smoothing tested and rejected (adds lag, raises ball error 3.0→5.6px).
- **Readout de-privileged:** `Rball`/`fit_y_readout` retrained on the seed's own decoded positions as
  pseudo-labels instead of true (x,y). Frozen binder/predictor/field/english throughout — inputs only.

## Gates (all on the full held-out sets, pre-registered bars)
| stage | gate | bar | result | |
|---|---|---|---|---|
| 1 | identity stability | >99% | **100%** (ball_ch5/paddle_ch1) | ✓ |
| 2–3 | specialization, config B | ball≥0.98 · pad≥0.95 · off≤0.10 | **1.00 / 1.00 · off −0.31/−0.02** | ✓ |
| 3 | budget (real seed, not jitter) | ≤16.5px · beats-CV ≥7/8 | **9.0px · 8/8** | ✓ |
| 4a | readout parity (feed #2) | Δ<0.03 vs privileged | **0.998 = 0.998 (Δ0.000)** | ✓ |
| 4c | english offset (feed #5) | corr≥0.99 | **1.000** → removable for free | ✓ |
- Seed error under config B: ball **3.0px**, paddle **3.1px** (vs the ~3px downstream budget). The 3.6px
  standalone Transporter ball is tightened to 3.0px by snapping to the motion blob near the keypoint.

## Stage 5 — closed loop + receipts (DONE)
- **Live `g3b_winsweep.WM` rewired pixels-only:** seeds the binder via `TransporterSeed` streamed per
  tick. Identity is **self-discovered each episode** — FIRE to launch (own-action memory), a LEFT/RIGHT
  **probe-wiggle** reveals the effector (paddle), motion picks the ball — then maintained by the
  Transporter's stable per-channel detectors. The control decision uses the **decoded** paddle x, not
  `core.info`. Readout is the pixels-only `Rball`. Clearing rate **12.6±0.5 b/1k-tk** (bar 10–14) —
  unchanged from the privileged version. GIF: `results/gen1c_winsweep_pixelseed.gif`.
- **Audit-after (`results/privileged_feeds.txt`): INFERENCE-purity gate CLEAN** — 0 blocking
  seed/position reads on the agent path. Remaining INFERENCE hits are all `core.bricks` (rung-2 occ /
  scoring) or `# BASELINE` reaction reads (eval baselines), and the eval/rollout/demo harnesses
  (`phaseb_rollout`, `watch_*`) are correctly classified EVAL-ONLY.
- **Pixel-seed BFO** (`results/bfo_scorecard_breakout_combined_pixelseed.{md,json}`): ball/paddle
  continuants + positions stay **ENCODED+USED** (R²1.00, sep 17.9×/5.9×); brick continuant
  ENCODED+USED (field); ball.velocity 0.64 (use-weak, ~unchanged). No regression on the banked rows.

## Banked vs not
- **Banked (rung 1 DONE):** feeds **#1 (binder seed)**, **#2 (readouts)**, and **#5 (english offset)**
  are removed with **no measured cost**. The deployed agent path consumes **no sim seed/position**.
  Identity + calibration fully game-agnostic; closed loop runs pixels-only at the same clearing rate.
- **Out of scope (explicitly flagged scaffolds, the next rungs):** initial occupancy `O` from
  `core.bricks` (feed #3, **rung 2** — induce the field from pixels) and `L_occ` target grids
  (feed #4, **rung 4**). These are the only remaining sim-state reads, both train/rollout-init.
- **Honest caveats:** cold-start identity needs the episode-initial probe-wiggle window (game-agnostic
  but adds a few warmup ticks); the ball seed is ~3px (snapped motion blob), at the budget edge but the
  binder absorbs it (specialization 1.00).

## Artifacts
`jepa/transporter_seed.py` · `jepa/audit_feeds.py` (+ `results/privileged_feeds.txt`) ·
`jepa/gen1c_foldin.py` (stages 2–4) · `results/gen1c_stage3.npz` · `results/gen1c_stage4.npz`.
Cost: no new training except two Ridge fits + Transporter forward passes.
