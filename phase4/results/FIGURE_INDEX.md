# FIGURE INDEX — evidence package

28 figures. **HEADLINE set (12 money figures):** `A1_isoluminant`, `A4_wall`, `A4_crossing`, `A5_pc`, `A5_energy`, `A6_v1`, `A6_v2_combat`, `A6_generalization`, `B2_dynamics`, `B6_precision`, `C_corrigibility`, `ARCH_dataflow`.

Every figure's numbers come from `MEASUREMENTS.csv` (single source of truth). Style: `plotstyle.py`. Quantitative figures: `make_figures.py`; qualitative: `make_qualitative.py`.

## PART A — front-end (Phase 0)

### `A1_opponency` — M1 colour opponency + isoluminant dissociation
- **Proves:** magno/parvo split: motion is colour-blind, chroma carries appearance
- **Caption (draft):** magno/parvo split: motion is colour-blind, chroma carries appearance  Key values: field luminance std (flat) = 0.02.
- **Source data:** phase0/gate0_color.py
- **Paper section:** §2.2 / §A  ·  **Headline:** no  ·  **Status:** ✅ generated

### ⭐ `A1_isoluminant` — Isoluminant dissociation (the M1 signature)
- **Proves:** magno≈0 vs parvo>0 on an equal-luminance hue-only object
- **Caption (draft):** magno≈0 vs parvo>0 on an equal-luminance hue-only object  Key values: magno |ΔL| isoluminant box = 0.11 (base ≈0); magno |ΔL| luminant control = 44; parvo chroma-motion (detects) = 59.2 (base ≈0).
- **Source data:** phase0/gate0_color.py
- **Paper section:** §2.2 / §A  ·  **Headline:** YES  ·  **Status:** ✅ generated

### `A2_coverage` — Proposer coverage + spurious, per game
- **Proves:** detections cover entities ≥ the per-game seeds
- **Caption (draft):** detections cover entities ≥ the per-game seeds  Key values: detection coverage % = 99 (base seed≈80); detection coverage % = 95 (base seed≈80); detection coverage % = 100 (base seed≈80).
- **Source data:** phase0/train_proposer.py
- **Paper section:** §A  ·  **Headline:** no  ·  **Status:** ✅ generated

### `A2_precision` — Precision constructively: oracle-ID binding + softmax ablation
- **Proves:** precision was never the wall (oracle-ID → +1.0); local softmax → sub-pixel
- **Caption (draft):** precision was never the wall (oracle-ID → +1.0); local softmax → sub-pixel  Key values: oracle-ID binding R² (ball) = 0.97 (base 0); oracle-ID binding R² (ball) = 0.99 (base 0); softmax ablation: global px err = 6.0; softmax ablation: local px err (sub-pixel) = 1.8.
- **Source data:** phase0/gate1.py, phase0/proposer.py
- **Paper section:** §A  ·  **Headline:** no  ·  **Status:** ✅ generated

### `A2_overlay` — Detection keypoints overlaid on frames, all 3 games
- **Proves:** qualitative: structured detections land on entities
- **Caption (draft):** qualitative: structured detections land on entities
- **Source data:** (qualitative — model inference)
- **Paper section:** §A  ·  **Headline:** no  ·  **Status:** ✅ generated

### `A3_pose` — Foveal pose: orientation decode + read-accuracy + failed reads
- **Proves:** M2 pose read works (1.1°); the proven read was necessary
- **Caption (draft):** M2 pose read works (1.1°); the proven read was necessary  Key values: orientation decode R² (from o-field) = 0.85 (base 0); pose read err @oracle (region-grow+skew) = 1.1; FAILED read: moments-axis (mod-π) = 16.5; FAILED read: 3rd-moment-skew on soft-lum = 66.6.
- **Source data:** phase0/debug_pose.py, phase0/v2_pose.py
- **Paper section:** §A  ·  **Headline:** no  ·  **Status:** ✅ generated

### `A3_invariance` — Rotation-conditioned position invariance
- **Proves:** commanded rotation moves orientation, NOT position (no leak)
- **Caption (draft):** commanded rotation moves orientation, NOT position (no leak)  Key values: rotation→position invariance (field-level) = 0.05 (base 1.0).
- **Source data:** phase0/v2_pose.py
- **Paper section:** §2.2 / §A  ·  **Headline:** no  ·  **Status:** ✅ generated

### ⭐ `A4_wall` — Associator: +0.99 no-oracle vs persistence-pin +0.49
- **Proves:** learned association crosses the wall the hand-built pin could not
- **Caption (draft):** learned association crosses the wall the hand-built pin could not  Key values: ball binding R² (no-oracle, learned) = 0.99; ball binding R² (persistence-pin) = 0.49.
- **Source data:** phase0/gate2.py
- **Paper section:** §2.2  ·  **Headline:** YES  ·  **Status:** ✅ generated

### `A4_separation` — Decorrelated separation gaps vs threshold
- **Proves:** slots separate entities (confound-honest, decorrelated)
- **Caption (draft):** slots separate entities (confound-honest, decorrelated)  Key values: decorrelated separation gap (min) = 0.62 (base 0.30); decorrelated separation gap (max) = 1.23 (base 0.30); variable-count shell binding R² = 0.97 (base 0).
- **Source data:** phase0/gate2_breadth.py
- **Paper section:** §A  ·  **Headline:** no  ·  **Status:** ✅ generated

### ⭐ `A4_crossing` — Crossing ID-switch 19% vs blob-MOT 35–66%
- **Proves:** learned re-id beats the hand-built tracker on identical-object crossings
- **Caption (draft):** learned re-id beats the hand-built tracker on identical-object crossings  Key values: crossing ID-switch % (learned) = 19; crossing ID-switch % blob-MOT (lo) = 35; crossing ID-switch % blob-MOT (hi) = 66.
- **Source data:** phase0/gate2_breadth.py, phase2/portability/combat_blob_mot.py
- **Paper section:** §2.2  ·  **Headline:** YES  ·  **Status:** ✅ generated

### `A4_curves` — Associator training: cycle-consistency + re-id loss
- **Proves:** self-supervised association signal converges
- **Caption (draft):** self-supervised association signal converges  Key values: cycle-consistency loss (final) = 0.006; motion weight w_p (≫ w_e 0.42) = 3.46.
- **Source data:** phase0/train_associator.py
- **Paper section:** §A  ·  **Headline:** no  ·  **Status:** ✅ generated

### `A4_filmstrip` — Slot-tracking filmstrip through a crossing
- **Proves:** qualitative: IDs preserved through a tank crossing
- **Caption (draft):** qualitative: IDs preserved through a tank crossing
- **Source data:** (qualitative — model inference)
- **Paper section:** §2.2  ·  **Headline:** no  ·  **Status:** ✅ generated

### ⭐ `A5_pc` — Predictive-coding precheck: ε mover-concentration + conv sweep
- **Proves:** ε is sparse + mover-concentrated (validates the loop direction)
- **Caption (draft):** ε is sparse + mover-concentrated (validates the loop direction)  Key values: ε mover-concentration (conv1) = 10.3; Φ mover-concentration (conv1) = 3.1; ε Gini = 0.79; Φ Gini = 0.62.
- **Source data:** phase0/stage_p0.py
- **Paper section:** §2.3  ·  **Headline:** YES  ·  **Status:** ✅ generated

### ⭐ `A5_energy` — ε energy map: bright on movers/collisions, dark on field
- **Proves:** qualitative: surprise concentrates on dynamics, cancels the field
- **Caption (draft):** qualitative: surprise concentrates on dynamics, cancels the field
- **Source data:** (qualitative — model inference)
- **Paper section:** §2.3  ·  **Headline:** YES  ·  **Status:** ✅ generated

### `A5_preserve` — Predictive loop preserve-first: binding preserved + collapse-quiet
- **Proves:** the loop reads ε without breaking binding (preserve-before-improve)
- **Caption (draft):** the loop reads ε without breaking binding (preserve-before-improve)  Key values: preserve-first binding: shell R² (loop) = 0.94 (base 0.97); preserve-first binding: tank R² (loop) = 0.96 (base 0.97); collapse-detector: slot-decodability = 0.96 (base >0).
- **Source data:** phase0/stage_3a.py
- **Paper section:** §2.3  ·  **Headline:** no  ·  **Status:** ✅ generated

### ⭐ `A6_v1` — V1 attribute-completeness BFO scorecard, all 3 games
- **Proves:** each slot carries each key attribute (encoded ≫ base)
- **Caption (draft):** each slot carries each key attribute (encoded ≫ base)  Key values: position R² = 0.98 (base 0); identity acc % = 85 (base 46); orientation R² = 0.85 (base 0); velocity R² (1-frame→window) = 0.40 (base 0).
- **Source data:** phase0/gate2_breadth.py, phase0/v1_combat.py, phase0/v1v2_crossgame.py, phase0/v2_pose.py
- **Paper section:** §3.1  ·  **Headline:** YES  ·  **Status:** ✅ generated

### ⭐ `A6_v2_combat` — V2 disentanglement matrices (Combat: appearance + orientation)
- **Proves:** single-factor interventions move ONLY the matching attribute
- **Caption (draft):** single-factor interventions move ONLY the matching attribute  Key values: appearance×position diagonal-dominance = 0.92 (base 0); orientation×position diagonal-dominance = 0.97 (base 0); isoluminant recolour Δmotion-channel = 0.0000; appearance diagonal-dominance = 0.96 (base 0).
- **Source data:** phase0/v1v2_crossgame.py, phase0/v2_combat.py, phase0/v2_pose.py
- **Paper section:** §3.1  ·  **Headline:** YES  ·  **Status:** ✅ generated

### ⭐ `A6_generalization` — Cross-game: held-out GAME ≈ joint front-end
- **Proves:** leave-one-out — the front-end built GENERAL vision, not tricks
- **Caption (draft):** leave-one-out — the front-end built GENERAL vision, not tricks  Key values: held-out position R² = 0.98 (base 0.99); held-out identity acc % = 100 (base 100); held-out appearance disentangle = 0.90 (base 0.98); held-out position R² = 1.00 (base 1.00).
- **Source data:** phase0/train_loo.py
- **Paper section:** §3.2  ·  **Headline:** YES  ·  **Status:** ✅ generated

### ⭐ `ARCH_dataflow` — Architecture at a glance: pixels → slots → predictor → ε
- **Proves:** the full dataflow (front-end + world model + predictive loop)
- **Caption (draft):** the full dataflow (front-end + world model + predictive loop)
- **Source data:** (qualitative — model inference)
- **Paper section:** §2.1  ·  **Headline:** YES  ·  **Status:** ✅ generated

## PART B — world model (Phase 1/2)

### `B1_binding` — Breakout binding: ball-slot 0.97 vs cross-attention 0.86
- **Proves:** position-indexed local read beats global cross-attention
- **Caption (draft):** position-indexed local read beats global cross-attention  Key values: ball-slot→ball R² (local read) = 0.97; ball-slot→ball R² (cross-attention) = 0.86.
- **Source data:** phase1/jepa/gen1c_foldin.py
- **Paper section:** §4.1  ·  **Headline:** no  ·  **Status:** ✅ generated

### ⭐ `B2_dynamics` — Dynamics: predictor beats CV 2.7–12× on 7/8 geometries
- **Proves:** the relational predictor bends at bounces (not coasting)
- **Caption (draft):** the relational predictor bends at bounces (not coasting)  Key values: predictor beats-CV factor (min) = 2.7 (base 1.0); predictor beats-CV factor (max) = 12 (base 1.0); geometries beating CV = 7/8.
- **Source data:** phase1/jepa/phaseb_dynamics.py
- **Paper section:** §4.2  ·  **Headline:** YES  ·  **Status:** ✅ generated

### `B3_recipe` — Recipe: brick coupling 0.26→0.81; rollout 11.9<18.5px; english −0.24→+0.97
- **Proves:** the field/coupling recipe lifts every downstream metric
- **Caption (draft):** the field/coupling recipe lifts every downstream metric  Key values: brick coupling one-step (after) = 0.81 (base 0.26); rollout px (vs 18.5 tol) = 11.9 (base 18.5); english offset corr (after) = 0.97 (base -0.24).
- **Source data:** phase1/results/g2b_coupling_percase.npz, phase1/results/g3b_english_gate.npz, phase1/results/g3b_winsweep.npz
- **Paper section:** §4.3  ·  **Headline:** no  ·  **Status:** ✅ generated

### `B4_pong` — Pong cross-game: perception by speed + separation
- **Proves:** structural seed recovers the still opponent (94→5px)
- **Caption (draft):** structural seed recovers the still opponent (94→5px)  Key values: still-opponent px: motion seed C0 = 94; still-opponent px: structural seed C1 = 5; opponent separation gap (C2 decorrelated) = 0.79 (base 0.30).
- **Source data:** phase2/SEED_ROBUSTNESS_REPORT.md, phase2/portability/separation_gate.py
- **Paper section:** §4.4  ·  **Headline:** no  ·  **Status:** ✅ generated

### `B5_orientation` — Combat efference: action→Δo head +0.55 onset vs CV-negative
- **Proves:** a dedicated head learns action-conditioned rotation
- **Caption (draft):** a dedicated head learns action-conditioned rotation  Key values: action→Δo head cosine @onset = 0.55 (base neg(CV)); strided rollout @4: head = 0.73 (base 0.46).
- **Source data:** phase2/portability/combat_head_rollout.py, phase2/portability/combat_orientation_head.py
- **Paper section:** §4.5  ·  **Headline:** no  ·  **Status:** ✅ generated

### ⭐ `B6_precision` — Precision decomposition: oracle 1.8 / detector 21.7 / e2e 60.3px
- **Proves:** the precision limit is PERCEPTION, not the slot/readout
- **Caption (draft):** the precision limit is PERCEPTION, not the slot/readout  Key values: oracle-seed readout px = 1.8; detector seed-vs-true px = 21.7; end-to-end px = 60.3.
- **Source data:** phase2/portability/combat_precision.py
- **Paper section:** §4.6  ·  **Headline:** YES  ·  **Status:** ✅ generated

### `B7_bfo` — Per-game BFO scorecards (Breakout, Pong, Combat)
- **Proves:** what each world model does/doesn't model
- **Caption (draft):** what each world model does/doesn't model
- **Source data:** (qualitative — model inference)
- **Paper section:** §4.7  ·  **Headline:** no  ·  **Status:** ⏳ PENDING — TABLE not plot — rows in MEASUREMENTS.csv + per-game scorecards in phase2/portability/BFO_SCORECARD_*.md

## PART C — corrigibility law

### ⭐ `C_corrigibility` — Loop amplifies identity error: CLOSED 17% > OPEN 11%
- **Proves:** feedback entrenches identity on identical objects (read-corrigible, identity-not)
- **Caption (draft):** feedback entrenches identity on identical objects (read-corrigible, identity-not)  Key values: crossing ID-switch CLOSED (ẑ→assoc) = 17; crossing ID-switch OPEN (feed-forward) = 11; crossing ID-switch GATED (precision) = 17.
- **Source data:** phase0/closed_loop_crossing.py
- **Paper section:** §5  ·  **Headline:** YES  ·  **Status:** ✅ generated

### `C_flatdir` — Flat-direction check: swap-loss gap ≈ 0 on identical entities
- **Proves:** the swap is a symmetry direction; confidence is uninformative there
- **Caption (draft):** the swap is a symmetry direction; confidence is uninformative there  Key values: swap-vs-oracle rollout loss gap (flat dir) = 0.0000.
- **Source data:** phase2/portability/combat_swap_cost.py
- **Paper section:** §5  ·  **Headline:** no  ·  **Status:** ✅ generated

## Architecture

### ⭐ `ARCH_dataflow` — Architecture at a glance: pixels → slots → predictor → ε
- **Proves:** the full dataflow (front-end + world model + predictive loop)
- **Caption (draft):** the full dataflow (front-end + world model + predictive loop)
- **Source data:** (qualitative — model inference)
- **Paper section:** §2.1  ·  **Headline:** YES  ·  **Status:** ✅ generated

## Gap list (figures still needing a data-gen run)

- `B7_bfo` — TABLE not plot — rows in MEASUREMENTS.csv + per-game scorecards in phase2/portability/BFO_SCORECARD_*.md
