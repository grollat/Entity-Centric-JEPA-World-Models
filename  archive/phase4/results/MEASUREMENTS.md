# MEASUREMENTS — single source of truth

77 rows · 50 reused (`measured`) · 27 fresh runs this session (`rerun`). Every number traces to a script or `.npz`; the paper cites this file.

| property | game | metric | value | baseline | source_script_or_npz | figure_id | paper_section | status |
|---|---|---|---|---|---|---|---|---|
| colour_opponency | synthetic | magno |ΔL| isoluminant box | 0.11 | ≈0 | phase0/gate0_color.py | A1_isoluminant | §2.2 | measured |
| colour_opponency | synthetic | magno |ΔL| luminant control | 44 | — | phase0/gate0_color.py | A1_isoluminant | §2.2 | measured |
| colour_opponency | synthetic | parvo chroma-motion (detects) | 59.2 | ≈0 | phase0/gate0_color.py | A1_isoluminant | §2.2 | measured |
| colour_opponency | synthetic | field luminance std (flat) | 0.02 | — | phase0/gate0_color.py | A1_opponency | §2.2 | measured |
| coverage | combat | detection coverage % | 99 | seed≈80 | phase0/train_proposer.py | A2_coverage | §A | measured |
| coverage | pong | detection coverage % | 95 | seed≈80 | phase0/train_proposer.py | A2_coverage | §A | measured |
| coverage | breakout | detection coverage % | 100 | seed≈80 | phase0/train_proposer.py | A2_coverage | §A | measured |
| precision | combat | oracle-ID binding R² (ball) | 0.97 | 0 | phase0/gate1.py | A2_precision | §A | measured |
| precision | breakout | oracle-ID binding R² (ball) | 0.99 | 0 | phase0/gate1.py | A2_precision | §A | measured |
| precision | breakout | softmax ablation: global px err | 6.0 | — | phase0/proposer.py | A2_precision | §A | measured |
| precision | breakout | softmax ablation: local px err (sub-pixel) | 1.8 | — | phase0/proposer.py | A2_precision | §A | measured |
| orientation | combat | orientation decode R² (from o-field) | 0.85 | 0 | phase0/v2_pose.py | A3_pose | §A | rerun |
| orientation | combat | pose read err @oracle (region-grow+skew) | 1.1 | — | phase0/debug_pose.py | A3_pose | §A | rerun |
| orientation | combat | FAILED read: moments-axis (mod-π) | 16.5 | — | phase0/debug_pose.py | A3_pose | §A | rerun |
| orientation | combat | FAILED read: 3rd-moment-skew on soft-lum | 66.6 | — | phase0/debug_pose.py | A3_pose | §A | rerun |
| orientation | combat | FAILED read: barrel-vec (farthest-mass) | 69.7 | — | phase0/debug_pose.py | A3_pose | §A | rerun |
| orientation | combat | rotation→position invariance (field-level) | 0.05 | 1.0 | phase0/v2_pose.py | A3_invariance | §2.2 | rerun |
| association | breakout | ball binding R² (no-oracle, learned) | 0.99 | — | phase0/gate2.py | A4_wall | §2.2 | measured |
| association | breakout | ball binding R² (persistence-pin) | 0.49 | — | phase0/gate2.py | A4_wall | §2.2 | measured |
| association | pong | decorrelated separation gap (min) | 0.62 | 0.30 | phase0/gate2_breadth.py | A4_separation | §A | measured |
| association | pong | decorrelated separation gap (max) | 1.23 | 0.30 | phase0/gate2_breadth.py | A4_separation | §A | measured |
| association | combat | crossing ID-switch % (learned) | 19 | — | phase0/gate2_breadth.py | A4_crossing | §2.2 | measured |
| association | combat | crossing ID-switch % blob-MOT (lo) | 35 | — | phase2/portability/combat_blob_mot.py | A4_crossing | §2.2 | measured |
| association | combat | crossing ID-switch % blob-MOT (hi) | 66 | — | phase2/portability/combat_blob_mot.py | A4_crossing | §2.2 | measured |
| association | combat | variable-count shell binding R² | 0.97 | 0 | phase0/gate2_breadth.py | A4_separation | §A | measured |
| association | combat | cycle-consistency loss (final) | 0.006 | — | phase0/train_associator.py | A4_curves | §A | measured |
| association | combat | motion weight w_p (≫ w_e 0.42) | 3.46 | — | phase0/train_associator.py | A4_curves | §A | measured |
| pc_loop | combat | ε mover-concentration (conv1) | 10.3 | — | phase0/stage_p0.py | A5_pc | §2.3 | measured |
| pc_loop | combat | Φ mover-concentration (conv1) | 3.1 | — | phase0/stage_p0.py | A5_pc | §2.3 | measured |
| pc_loop | combat | ε Gini | 0.79 | — | phase0/stage_p0.py | A5_pc | §2.3 | measured |
| pc_loop | combat | Φ Gini | 0.62 | — | phase0/stage_p0.py | A5_pc | §2.3 | measured |
| pc_loop | combat | field cancellation ε/Φ on static | 0.23 | 1.0 | phase0/stage_p0.py | A5_pc | §2.3 | measured |
| pc_loop | combat | preserve-first binding: shell R² (loop) | 0.94 | 0.97 | phase0/stage_3a.py | A5_preserve | §2.3 | measured |
| pc_loop | combat | preserve-first binding: tank R² (loop) | 0.96 | 0.97 | phase0/stage_3a.py | A5_preserve | §2.3 | measured |
| pc_loop | combat | collapse-detector: slot-decodability | 0.96 | >0 | phase0/stage_3a.py | A5_preserve | §2.3 | measured |
| v1_encoding | combat | position R² | 0.98 | 0 | phase0/v1_combat.py | A6_v1 | §3.1 | rerun |
| v1_encoding | combat | identity acc % | 85 | 46 | phase0/v1_combat.py | A6_v1 | §3.1 | rerun |
| v1_encoding | combat | orientation R² | 0.85 | 0 | phase0/v2_pose.py | A6_v1 | §3.1 | rerun |
| v1_encoding | combat | velocity R² (1-frame→window) | 0.40 | 0 | phase0/v1_combat.py | A6_v1 | §3.1 | rerun |
| v1_encoding | combat | presence/variable-count binding R² | 0.97 | 0 | phase0/gate2_breadth.py | A6_v1 | §3.1 | measured |
| v1_encoding | pong | position R² | 1.00 | 0 | phase0/v1v2_crossgame.py | A6_v1 | §3.1 | rerun |
| v1_encoding | pong | identity acc % | 100 | 33 | phase0/v1v2_crossgame.py | A6_v1 | §3.1 | rerun |
| v1_encoding | pong | velocity R² (1-frame→window) | 0.36 | 0 | phase0/v1v2_crossgame.py | A6_v1 | §3.1 | rerun |
| v1_encoding | breakout | position R² | 0.99 | 0 | phase0/v1v2_crossgame.py | A6_v1 | §3.1 | rerun |
| v1_encoding | breakout | identity acc % | 100 | 50 | phase0/v1v2_crossgame.py | A6_v1 | §3.1 | rerun |
| v1_encoding | breakout | velocity R² (1-frame→window) | 0.13 | 0 | phase0/v1v2_crossgame.py | A6_v1 | §3.1 | rerun |
| v2_disentangle | combat | appearance×position diagonal-dominance | 0.92 | 0 | phase0/v2_combat.py | A6_v2_combat | §3.1 | rerun |
| v2_disentangle | combat | orientation×position diagonal-dominance | 0.97 | 0 | phase0/v2_pose.py | A6_v2_combat | §3.1 | rerun |
| v2_disentangle | combat | isoluminant recolour Δmotion-channel | 0.0000 | — | phase0/v2_combat.py | A6_v2_combat | §3.1 | rerun |
| v2_disentangle | pong | appearance diagonal-dominance | 0.96 | 0 | phase0/v1v2_crossgame.py | A6_v2_combat | §3.1 | rerun |
| v2_disentangle | breakout | appearance diagonal-dominance | 0.98 | 0 | phase0/v1v2_crossgame.py | A6_v2_combat | §3.1 | rerun |
| generalization | breakout | held-out position R² | 0.98 | 0.99 | phase0/train_loo.py | A6_generalization | §3.2 | rerun |
| generalization | breakout | held-out identity acc % | 100 | 100 | phase0/train_loo.py | A6_generalization | §3.2 | rerun |
| generalization | breakout | held-out appearance disentangle | 0.90 | 0.98 | phase0/train_loo.py | A6_generalization | §3.2 | rerun |
| generalization | pong | held-out position R² | 1.00 | 1.00 | phase0/train_loo.py | A6_generalization | §3.2 | rerun |
| generalization | pong | held-out identity acc % | 100 | 100 | phase0/train_loo.py | A6_generalization | §3.2 | rerun |
| generalization | pong | held-out appearance disentangle | 0.99 | 0.96 | phase0/train_loo.py | A6_generalization | §3.2 | rerun |
| binding | breakout | ball-slot→ball R² (local read) | 0.97 | — | phase1/jepa/gen1c_foldin.py | B1_binding | §4.1 | measured |
| binding | breakout | ball-slot→ball R² (cross-attention) | 0.86 | — | phase1/jepa/gen1c_foldin.py | B1_binding | §4.1 | measured |
| dynamics | breakout | predictor beats-CV factor (min) | 2.7 | 1.0 | phase1/jepa/phaseb_dynamics.py | B2_dynamics | §4.2 | measured |
| dynamics | breakout | predictor beats-CV factor (max) | 12 | 1.0 | phase1/jepa/phaseb_dynamics.py | B2_dynamics | §4.2 | measured |
| dynamics | breakout | geometries beating CV | 7/8 | — | phase1/jepa/phaseb_dynamics.py | B2_dynamics | §4.2 | measured |
| recipe | breakout | brick coupling one-step (after) | 0.81 | 0.26 | phase1/results/g2b_coupling_percase.npz | B3_recipe | §4.3 | measured |
| recipe | breakout | rollout px (vs 18.5 tol) | 11.9 | 18.5 | phase1/results/g3b_winsweep.npz | B3_recipe | §4.3 | measured |
| recipe | breakout | english offset corr (after) | 0.97 | -0.24 | phase1/results/g3b_english_gate.npz | B3_recipe | §4.3 | measured |
| pong_perception | pong | still-opponent px: motion seed C0 | 94 | — | phase2/SEED_ROBUSTNESS_REPORT.md | B4_pong | §4.4 | measured |
| pong_perception | pong | still-opponent px: structural seed C1 | 5 | — | phase2/SEED_ROBUSTNESS_REPORT.md | B4_pong | §4.4 | measured |
| pong_perception | pong | opponent separation gap (C2 decorrelated) | 0.79 | 0.30 | phase2/portability/separation_gate.py | B4_pong | §4.4 | measured |
| orientation_wm | combat | action→Δo head cosine @onset | 0.55 | neg(CV) | phase2/portability/combat_orientation_head.py | B5_orientation | §4.5 | measured |
| orientation_wm | combat | strided rollout @4: head | 0.73 | 0.46 | phase2/portability/combat_head_rollout.py | B5_orientation | §4.5 | measured |
| precision_decomp | combat | oracle-seed readout px | 1.8 | — | phase2/portability/combat_precision.py | B6_precision | §4.6 | measured |
| precision_decomp | combat | detector seed-vs-true px | 21.7 | — | phase2/portability/combat_precision.py | B6_precision | §4.6 | measured |
| precision_decomp | combat | end-to-end px | 60.3 | — | phase2/portability/combat_precision.py | B6_precision | §4.6 | measured |
| corrigibility | combat | crossing ID-switch CLOSED (ẑ→assoc) | 17 | — | phase0/closed_loop_crossing.py | C_corrigibility | §5 | measured |
| corrigibility | combat | crossing ID-switch OPEN (feed-forward) | 11 | — | phase0/closed_loop_crossing.py | C_corrigibility | §5 | measured |
| corrigibility | combat | crossing ID-switch GATED (precision) | 17 | — | phase0/closed_loop_crossing.py | C_corrigibility | §5 | measured |
| corrigibility | combat | swap-vs-oracle rollout loss gap (flat dir) | 0.0000 | — | phase2/portability/combat_swap_cost.py | C_flatdir | §5 | measured |
