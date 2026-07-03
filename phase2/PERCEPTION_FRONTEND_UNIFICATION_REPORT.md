# Perception Front-End Unification — Report (2026-06-22)

**Question:** can ONE variable-count motion⊕appearance front-end (`FusedFrontEnd`) replace the per-game seed
selection (learned Transporter for Breakout/Pong, explicit blob-MOT for Combat), with zero per-game constants?

## VERDICT: **FAIL** at Gate 1 (Breakout binding) — the learned / precise fixed-count detector is **load-bearing**.
The spec's structural hypothesis *"variable-count subsumes fixed-count"* is **REFUTED at the precision level**:
the variable-count tracker's identity churn + centroid noise degrade fixed-count binding that a precise
fixed-count detector (learned OR simple-blob) does trivially. Stopped at the first decisive failing gate.

## Gate results (fused vs reference, identical evals)

| Gate | reference | FusedFrontEnd | verdict |
|---|---|---|---|
| **1. Breakout binding** (ball-slot→ball R²) | TRUE +1.00 / MOTION-blob +1.00 / Transporter ~0.97 | **+0.49** (off +0.27, sep +0.22) | **FAIL** |
| **5. Combat no-regression** (tank/shell/spurious) | blob-MOT 81% / 88% / 20% | 99% / **69%** / 29% | tanks↑↑, shells↓ (partial) |
| 2–4 (Breakout dynamics, Pong still-opp, Pong separation) | — | not run (Gate 1 decisive) | — |

## What DID generalize (the honest positive)
The **magno⊕parvo perception** generalizes — coverage / still-object detection is *better* than the per-game
baselines, via image-derived thresholds + static-field subtraction:
- Combat **tanks 81→99%** (parvo catches the still-aiming tank that motion-only missed).
- Breakout **ball in seed slots 97%** (static-field subtraction removes the colored-brick field so the ball
  isn't lost to a brick — a single intensity threshold can't, since bricks span 80–130 at high mass while the
  ball/paddle are tiny mass).
So "catch the still/slow object" — the thing Pong needed — *does* fall out of the appearance channel generically.

## What did NOT generalize (why the learned/precise detector is load-bearing)
1. **Breakout binding precision (Gate 1):** ball R² **+0.49** vs +1.00. The ball is *seeded* 97% but *bound*
   poorly because (a) the variable-count `mot_to_slots` assignment is unstable — the ball's track-id re-spawns
   and migrates between slots, so no fixed slot consistently holds it; (b) the tracker centroid (CV+coast+
   region-grow) is noisier than a precise blob/keypoint centroid. A simple precise 2-blob seed AND the learned
   Transporter both give +1.00 → it is the **variable-count tracking overhead**, not "learned vs hand-built",
   that breaks fixed-count binding.
2. **Combat shells (Gate 5):** self-calibration + cross-game ES plateau at **69%** vs blob-MOT 88%. Two ES
   objectives (plain, and motion-weighted-recon shell-sensitive) both failed to recover it — shells are
   *downstream-cheap* (tiny, intermittent, tank-dominated objective), so the label-free objective won't pressure
   the hand-tuned shell coast/precision. The refactored magno path itself scores ~62% magno-only vs blob-MOT 88%.

## Generality audit (the constants, all image-derived — what the front-end actually uses)
| Combat constant (old) | replaced by (general, per-frame) |
|---|---|
| `WALL_LEVEL=150` / region floor `<30` | **θ_bg** = adaptive 3-class Otsu (merges upper classes when one bright cluster → fieldless games get bg|entity, field games wall|entity) + **static-field subtraction** (temporal median ⇒ bricks/walls excluded for any #levels) |
| frame-diff `thr=40` | **θ_d = 0.3·θ_bg** (a pixel "moved" iff it changed ≳30% of the entity contrast) |
| `tank_region=10` size split | **ρ** = valley of 1-D 2-means on the candidate-size distribution |
| assoc `gate=11` | **gate = gate_c · p90(inter-frame motion)** (tracks the FAST entities, not the median) |
| `kill/confirm/min_move/α/rho_scale` | **cross-game ES** (CMA-style elitist) on a **label-free** downstream objective (JEPA multi-step align + motion-weighted recon), optimized jointly on **Combat+Pong with Breakout HELD OUT** → `gate_c=2.51, kill_small=4, kill_large=9, confirm=2, min_move=3.13, rho_scale=1.11` (J 0.90 vs 1.0) |

Zero per-game branches/constants in the front-end path (verified). The size-aware spawn-suppression and
region-grow-centroid-always are size-derived refinements, not per-game.

## Decision
- **Do NOT collapse to one explicit variable-count front-end.** Keep the per-game seed (learned Transporter for
  fixed-count Breakout/Pong; blob-MOT for variable-count Combat) — the precision/identity stability of a
  fixed-count detector is load-bearing for binding, and blob-MOT's shell tuning is load-bearing for Combat.
- **The descaffolding is NOT closed.** The remaining-honest path to one mechanism is a **learned variable-count
  tracker** (sub-pixel keypoints + learned association, one general mechanism) — the spec's own fallback — but
  that is the deferred differentiable-tracker research build (soft-attention collapse risk), out of scope here.
- **Net:** perception (magno⊕parvo coverage) unifies and generalizes; variable-count **tracking/binding-precision**
  does not. The unification claim holds for *detection coverage*, fails for *binding precision*.

## FOLLOW-UP Part 1 — churn-vs-centroid diagnostic (2026-06-22): the +0.49 is CHURN, not precision
The report above attributed Breakout's ball R²+0.49 to TWO causes (identity churn + centroid noise) without
separating them. Part 1 separates them with ORACLE-IDENTITY pinning — assign each fused detection to a slot by its
nearest TRUE entity (perfect identity, the SAME noisy fused centroids) → isolates centroid precision:

| seed (Breakout binding) | ball-slot→ball R² |
|---|---|
| TRUE / MOTION-blob / Transporter | +1.00 / +1.00 / ~0.97 |
| FUSED (unpinned, track-id churns) | **+0.49** |
| FUSED self-contained NN-pin (buggy: matched to PREV pos → loses fast ball) | +0.10 |
| **FUSED oracle-identity (perfect ID, same centroids)** | **+1.00** |

**VERDICT: CHURN-DOMINATED.** With identity fixed, the fused centroids bind the ball at **+1.00** = the precise
reference ⇒ the centroids are sub-pixel-fine; the entire +0.49 loss is identity churn (the ball's permanent track
re-spawns/migrates between slots). This is recoverable WITHOUT the learned/differentiable tracker — the earlier
"sub-pixel precision is load-bearing" attribution was WRONG. ⇒ Part 2 (persistence-keyed identity-pin) is warranted.
`fused_gate1_breakout.py` (+ pin_slots, oracle-ID).

## FOLLOW-UP Part 2 — identity-pin does NOT recover the churn; the wall is DATA ASSOCIATION (2026-06-22)
Part 1 said churn (recoverable in principle). Part 2 tested whether a self-contained PERSISTENCE-KEYED identity-pin
captures it. THREE implementations, all on the SAME fused centroids, Breakout ball-slot→ball R²:

| identity-pin implementation | ball R² |
|---|---|
| unpinned (track-id churns) | +0.49 |
| track-level maturity-pin (wider re-acq gate + revocable coast + spawn-suppress, keyed on track age) | +0.34–0.40 |
| slot-level NN-pin (match to previous position) | +0.10 |
| slot-level CV-pin (velocity predict + bounce-robust 2nd pass) | +0.24 |
| **oracle-identity (true assignment, same centroids)** | **+1.00** |

**VERDICT: a measured-signal identity-pin is NOT enough — every self-contained pin scored BELOW the churning
baseline (+0.49), far below oracle +1.00.** The hard part is robust IDENTITY ASSOCIATION: knowing which detection
is the ball frame-to-frame through FREQUENT BOUNCES (CV overshoots a velocity reversal by ~2×speed) and amid
spurious detections (wider re-acq gates then cause ball↔paddle mis-association — separation went NEGATIVE). A
persistence threshold does not supply data association; true state (oracle) or a learned tracker does. So:
- **Refined load-bearing factor:** identity/data ASSOCIATION, NOT sub-pixel centroid precision (the original
  report's attribution was wrong — Part 1) and NOT a simple persistence switch (Part 2).
- **Decision unchanged but for the right reason:** keep per-game seed; the one-mechanism path is the LEARNED
  variable-count tracker (learned association/re-id), the deferred collapse-risk build. Descaffolding NOT closed.

## Files
`fused_frontend.py` (the single front-end), `fused_frontend_optimize.py` (cross-game ES, held-out Breakout),
`fused_gate1_breakout.py` (Gate 1), `results/fused_frontend_knobs.npz`.
