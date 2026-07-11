"""
SINGLE SOURCE OF TRUTH for the evidence package. Every reported number is ONE row here, with its source
script/npz and the figure + paper-section it serves. `MEASUREMENTS.csv/.md` and every figure are generated from
this module — no number is hand-retyped anywhere else.

status:  measured = reused from an existing report/npz (cited);  rerun = a fresh run THIS session (cited script).
Run `python evidence.py` to (re)emit MEASUREMENTS.csv + MEASUREMENTS.md.
"""
from __future__ import annotations
import os, csv

R = os.path.dirname(os.path.abspath(__file__))

# ---- FIGURES: id → metadata for FIGURE_INDEX (headline flag = money figure) ----
FIGURES = [
    # PART A — front-end (phase 0)
    ("A1_opponency", "M1 colour opponency + isoluminant dissociation", "magno/parvo split: motion is colour-blind, chroma carries appearance", "§2.2 / §A", False),
    ("A1_isoluminant", "Isoluminant dissociation (the M1 signature)", "magno≈0 vs parvo>0 on an equal-luminance hue-only object", "§2.2 / §A", True),
    ("A2_coverage", "Proposer coverage + spurious, per game", "detections cover entities ≥ the per-game seeds", "§A", False),
    ("A2_precision", "Precision constructively: oracle-ID binding + softmax ablation", "precision was never the wall (oracle-ID → +1.0); local softmax → sub-pixel", "§A", False),
    ("A2_overlay", "Detection keypoints overlaid on frames, all 3 games", "qualitative: structured detections land on entities", "§A", False),
    ("A3_pose", "Foveal pose: orientation decode + read-accuracy + failed reads", "M2 pose read works (1.1°); the proven read was necessary", "§A", False),
    ("A3_invariance", "Rotation-conditioned position invariance", "commanded rotation moves orientation, NOT position (no leak)", "§2.2 / §A", False),
    ("A4_wall", "Associator: +0.99 no-oracle vs persistence-pin +0.49", "learned association crosses the wall the hand-built pin could not", "§2.2", True),
    ("A4_separation", "Decorrelated separation gaps vs threshold", "slots separate entities (confound-honest, decorrelated)", "§A", False),
    ("A4_crossing", "Crossing ID-switch 19% vs blob-MOT 35–66%", "learned re-id beats the hand-built tracker on identical-object crossings", "§2.2", True),
    ("A4_curves", "Associator training: cycle-consistency + re-id loss", "self-supervised association signal converges", "§A", False),
    ("A4_filmstrip", "Slot-tracking filmstrip through a crossing", "qualitative: IDs preserved through a tank crossing", "§2.2", False),
    ("A5_pc", "Predictive-coding precheck: ε mover-concentration + conv sweep", "ε is sparse + mover-concentrated (validates the loop direction)", "§2.3", True),
    ("A5_energy", "ε energy map: bright on movers/collisions, dark on field", "qualitative: surprise concentrates on dynamics, cancels the field", "§2.3", True),
    ("A5_preserve", "Predictive loop preserve-first: binding preserved + collapse-quiet", "the loop reads ε without breaking binding (preserve-before-improve)", "§2.3", False),
    ("A6_v1", "V1 attribute-completeness BFO scorecard, all 3 games", "each slot carries each key attribute (encoded ≫ base)", "§3.1", True),
    ("A6_v2_combat", "V2 disentanglement matrices (Combat: appearance + orientation)", "single-factor interventions move ONLY the matching attribute", "§3.1", True),
    ("A6_generalization", "Cross-game: held-out GAME ≈ joint front-end", "leave-one-out — the front-end built GENERAL vision, not tricks", "§3.2", True),
    # PART B — world model (phase 1/2)
    ("B1_binding", "Breakout binding: ball-slot 0.97 vs cross-attention 0.86", "position-indexed local read beats global cross-attention", "§4.1", False),
    ("B2_dynamics", "Dynamics: predictor beats CV 2.7–12× on 7/8 geometries", "the relational predictor bends at bounces (not coasting)", "§4.2", True),
    ("B3_recipe", "Recipe: brick coupling 0.26→0.81; rollout 11.9<18.5px; english −0.24→+0.97", "the field/coupling recipe lifts every downstream metric", "§4.3", False),
    ("B4_pong", "Pong cross-game: perception by speed + separation", "structural seed recovers the still opponent (94→5px)", "§4.4", False),
    ("B5_orientation", "Combat efference: action→Δo head +0.55 onset vs CV-negative", "a dedicated head learns action-conditioned rotation", "§4.5", False),
    ("B6_precision", "Precision decomposition: oracle 1.8 / detector 21.7 / e2e 60.3px", "the precision limit is PERCEPTION, not the slot/readout", "§4.6", True),
    ("B7_bfo", "Per-game BFO scorecards (Breakout, Pong, Combat)", "what each world model does/doesn't model", "§4.7", False),
    # PART C — corrigibility law
    ("C_corrigibility", "Loop amplifies identity error: CLOSED 17% > OPEN 11%", "feedback entrenches identity on identical objects (read-corrigible, identity-not)", "§5", True),
    ("C_flatdir", "Flat-direction check: swap-loss gap ≈ 0 on identical entities", "the swap is a symmetry direction; confidence is uninformative there", "§5", False),
    # architecture
    ("ARCH_dataflow", "Architecture at a glance: pixels → slots → predictor → ε", "the full dataflow (front-end + world model + predictive loop)", "§2.1", True),
]

# ---- ROWS: every reported number. (property, game, metric, value, baseline, source, figure_id, section, status) ----
M, RR = "measured", "rerun"
ROWS = [
    # A1 — M1 opponency (gate0_color.py, prior session → measured)
    ("colour_opponency", "synthetic", "magno |ΔL| isoluminant box", "0.11", "≈0", "phase0/gate0_color.py", "A1_isoluminant", "§2.2", M),
    ("colour_opponency", "synthetic", "magno |ΔL| luminant control", "44", "—", "phase0/gate0_color.py", "A1_isoluminant", "§2.2", M),
    ("colour_opponency", "synthetic", "parvo chroma-motion (detects)", "59.2", "≈0", "phase0/gate0_color.py", "A1_isoluminant", "§2.2", M),
    ("colour_opponency", "synthetic", "field luminance std (flat)", "0.02", "—", "phase0/gate0_color.py", "A1_opponency", "§2.2", M),
    # A2 — proposer coverage + precision (train_proposer/gate1, prior → measured)
    ("coverage", "combat", "detection coverage %", "99", "seed≈80", "phase0/train_proposer.py", "A2_coverage", "§A", M),
    ("coverage", "pong", "detection coverage %", "95", "seed≈80", "phase0/train_proposer.py", "A2_coverage", "§A", M),
    ("coverage", "breakout", "detection coverage %", "100", "seed≈80", "phase0/train_proposer.py", "A2_coverage", "§A", M),
    ("precision", "combat", "oracle-ID binding R² (ball)", "0.97", "0", "phase0/gate1.py", "A2_precision", "§A", M),
    ("precision", "breakout", "oracle-ID binding R² (ball)", "0.99", "0", "phase0/gate1.py", "A2_precision", "§A", M),
    ("precision", "breakout", "softmax ablation: global px err", "6.0", "—", "phase0/proposer.py", "A2_precision", "§A", M),
    ("precision", "breakout", "softmax ablation: local px err (sub-pixel)", "1.8", "—", "phase0/proposer.py", "A2_precision", "§A", M),
    # A3 — foveal pose (foveal.py/debug_pose.py/v2_pose.py, rerun this session)
    ("orientation", "combat", "orientation decode R² (from o-field)", "0.85", "0", "phase0/v2_pose.py", "A3_pose", "§A", RR),
    ("orientation", "combat", "pose read err @oracle (region-grow+skew)", "1.1", "—", "phase0/debug_pose.py", "A3_pose", "§A", RR),
    ("orientation", "combat", "FAILED read: moments-axis (mod-π)", "16.5", "—", "phase0/debug_pose.py", "A3_pose", "§A", RR),
    ("orientation", "combat", "FAILED read: 3rd-moment-skew on soft-lum", "66.6", "—", "phase0/debug_pose.py", "A3_pose", "§A", RR),
    ("orientation", "combat", "FAILED read: barrel-vec (farthest-mass)", "69.7", "—", "phase0/debug_pose.py", "A3_pose", "§A", RR),
    ("orientation", "combat", "rotation→position invariance (field-level)", "0.05", "1.0", "phase0/v2_pose.py", "A3_invariance", "§2.2", RR),
    # A4 — associator (gate2/gate2_breadth/v2_presence)
    ("association", "breakout", "ball binding R² (no-oracle, learned)", "0.99", "—", "phase0/gate2.py", "A4_wall", "§2.2", M),
    ("association", "breakout", "ball binding R² (persistence-pin)", "0.49", "—", "phase0/gate2.py", "A4_wall", "§2.2", M),
    ("association", "pong", "decorrelated separation gap (min)", "0.62", "0.30", "phase0/gate2_breadth.py", "A4_separation", "§A", M),
    ("association", "pong", "decorrelated separation gap (max)", "1.23", "0.30", "phase0/gate2_breadth.py", "A4_separation", "§A", M),
    ("association", "combat", "crossing ID-switch % (learned)", "19", "—", "phase0/gate2_breadth.py", "A4_crossing", "§2.2", M),
    ("association", "combat", "crossing ID-switch % blob-MOT (lo)", "35", "—", "phase2/portability/combat_blob_mot.py", "A4_crossing", "§2.2", M),
    ("association", "combat", "crossing ID-switch % blob-MOT (hi)", "66", "—", "phase2/portability/combat_blob_mot.py", "A4_crossing", "§2.2", M),
    ("association", "combat", "variable-count shell binding R²", "0.97", "0", "phase0/gate2_breadth.py", "A4_separation", "§A", M),
    ("association", "combat", "cycle-consistency loss (final)", "0.006", "—", "phase0/train_associator.py", "A4_curves", "§A", M),
    ("association", "combat", "motion weight w_p (≫ w_e 0.42)", "3.46", "—", "phase0/train_associator.py", "A4_curves", "§A", M),
    # A5 — predictive-coding (stage_p0/stage_3a)
    ("pc_loop", "combat", "ε mover-concentration (conv1)", "10.3", "—", "phase0/stage_p0.py", "A5_pc", "§2.3", M),
    ("pc_loop", "combat", "Φ mover-concentration (conv1)", "3.1", "—", "phase0/stage_p0.py", "A5_pc", "§2.3", M),
    ("pc_loop", "combat", "ε Gini", "0.79", "—", "phase0/stage_p0.py", "A5_pc", "§2.3", M),
    ("pc_loop", "combat", "Φ Gini", "0.62", "—", "phase0/stage_p0.py", "A5_pc", "§2.3", M),
    ("pc_loop", "combat", "field cancellation ε/Φ on static", "0.23", "1.0", "phase0/stage_p0.py", "A5_pc", "§2.3", M),
    ("pc_loop", "combat", "preserve-first binding: shell R² (loop)", "0.94", "0.97", "phase0/stage_3a.py", "A5_preserve", "§2.3", M),
    ("pc_loop", "combat", "preserve-first binding: tank R² (loop)", "0.96", "0.97", "phase0/stage_3a.py", "A5_preserve", "§2.3", M),
    ("pc_loop", "combat", "collapse-detector: slot-decodability", "0.96", ">0", "phase0/stage_3a.py", "A5_preserve", "§2.3", M),
    # A6 — V1 attribute encoding (rerun this session: v1_combat / v1v2_crossgame)
    ("v1_encoding", "combat", "position R²", "0.98", "0", "phase0/v1_combat.py", "A6_v1", "§3.1", RR),
    ("v1_encoding", "combat", "identity acc %", "85", "46", "phase0/v1_combat.py", "A6_v1", "§3.1", RR),
    ("v1_encoding", "combat", "orientation R²", "0.85", "0", "phase0/v2_pose.py", "A6_v1", "§3.1", RR),
    ("v1_encoding", "combat", "velocity R² (1-frame→window)", "0.40", "0", "phase0/v1_combat.py", "A6_v1", "§3.1", RR),
    ("v1_encoding", "combat", "presence/variable-count binding R²", "0.97", "0", "phase0/gate2_breadth.py", "A6_v1", "§3.1", M),
    ("v1_encoding", "pong", "position R²", "1.00", "0", "phase0/v1v2_crossgame.py", "A6_v1", "§3.1", RR),
    ("v1_encoding", "pong", "identity acc %", "100", "33", "phase0/v1v2_crossgame.py", "A6_v1", "§3.1", RR),
    ("v1_encoding", "pong", "velocity R² (1-frame→window)", "0.36", "0", "phase0/v1v2_crossgame.py", "A6_v1", "§3.1", RR),
    ("v1_encoding", "breakout", "position R²", "0.99", "0", "phase0/v1v2_crossgame.py", "A6_v1", "§3.1", RR),
    ("v1_encoding", "breakout", "identity acc %", "100", "50", "phase0/v1v2_crossgame.py", "A6_v1", "§3.1", RR),
    ("v1_encoding", "breakout", "velocity R² (1-frame→window)", "0.13", "0", "phase0/v1v2_crossgame.py", "A6_v1", "§3.1", RR),
    # A6 — V2 disentanglement (rerun)
    ("v2_disentangle", "combat", "appearance×position diagonal-dominance", "0.92", "0", "phase0/v2_combat.py", "A6_v2_combat", "§3.1", RR),
    ("v2_disentangle", "combat", "orientation×position diagonal-dominance", "0.97", "0", "phase0/v2_pose.py", "A6_v2_combat", "§3.1", RR),
    ("v2_disentangle", "combat", "isoluminant recolour Δmotion-channel", "0.0000", "—", "phase0/v2_combat.py", "A6_v2_combat", "§3.1", RR),
    ("v2_disentangle", "pong", "appearance diagonal-dominance", "0.96", "0", "phase0/v1v2_crossgame.py", "A6_v2_combat", "§3.1", RR),
    ("v2_disentangle", "breakout", "appearance diagonal-dominance", "0.98", "0", "phase0/v1v2_crossgame.py", "A6_v2_combat", "§3.1", RR),
    # A6 — generalization (rerun: train_loo)
    ("generalization", "breakout", "held-out position R²", "0.98", "0.99", "phase0/train_loo.py", "A6_generalization", "§3.2", RR),
    ("generalization", "breakout", "held-out identity acc %", "100", "100", "phase0/train_loo.py", "A6_generalization", "§3.2", RR),
    ("generalization", "breakout", "held-out appearance disentangle", "0.90", "0.98", "phase0/train_loo.py", "A6_generalization", "§3.2", RR),
    ("generalization", "pong", "held-out position R²", "1.00", "1.00", "phase0/train_loo.py", "A6_generalization", "§3.2", RR),
    ("generalization", "pong", "held-out identity acc %", "100", "100", "phase0/train_loo.py", "A6_generalization", "§3.2", RR),
    ("generalization", "pong", "held-out appearance disentangle", "0.99", "0.96", "phase0/train_loo.py", "A6_generalization", "§3.2", RR),
    # PART B — world model
    ("binding", "breakout", "ball-slot→ball R² (local read)", "0.97", "—", "phase1/jepa/gen1c_foldin.py", "B1_binding", "§4.1", M),
    ("binding", "breakout", "ball-slot→ball R² (cross-attention)", "0.86", "—", "phase1/jepa/gen1c_foldin.py", "B1_binding", "§4.1", M),
    ("dynamics", "breakout", "predictor beats-CV factor (min)", "2.7", "1.0", "phase1/jepa/phaseb_dynamics.py", "B2_dynamics", "§4.2", M),
    ("dynamics", "breakout", "predictor beats-CV factor (max)", "12", "1.0", "phase1/jepa/phaseb_dynamics.py", "B2_dynamics", "§4.2", M),
    ("dynamics", "breakout", "geometries beating CV", "7/8", "—", "phase1/jepa/phaseb_dynamics.py", "B2_dynamics", "§4.2", M),
    ("recipe", "breakout", "brick coupling one-step (after)", "0.81", "0.26", "phase1/results/g2b_coupling_percase.npz", "B3_recipe", "§4.3", M),
    ("recipe", "breakout", "rollout px (vs 18.5 tol)", "11.9", "18.5", "phase1/results/g3b_winsweep.npz", "B3_recipe", "§4.3", M),
    ("recipe", "breakout", "english offset corr (after)", "0.97", "-0.24", "phase1/results/g3b_english_gate.npz", "B3_recipe", "§4.3", M),
    ("pong_perception", "pong", "still-opponent px: motion seed C0", "94", "—", "phase2/SEED_ROBUSTNESS_REPORT.md", "B4_pong", "§4.4", M),
    ("pong_perception", "pong", "still-opponent px: structural seed C1", "5", "—", "phase2/SEED_ROBUSTNESS_REPORT.md", "B4_pong", "§4.4", M),
    ("pong_perception", "pong", "opponent separation gap (C2 decorrelated)", "0.79", "0.30", "phase2/portability/separation_gate.py", "B4_pong", "§4.4", M),
    ("orientation_wm", "combat", "action→Δo head cosine @onset", "0.55", "neg(CV)", "phase2/portability/combat_orientation_head.py", "B5_orientation", "§4.5", M),
    ("orientation_wm", "combat", "strided rollout @4: head", "0.73", "0.46", "phase2/portability/combat_head_rollout.py", "B5_orientation", "§4.5", M),
    ("precision_decomp", "combat", "oracle-seed readout px", "1.8", "—", "phase2/portability/combat_precision.py", "B6_precision", "§4.6", M),
    ("precision_decomp", "combat", "detector seed-vs-true px", "21.7", "—", "phase2/portability/combat_precision.py", "B6_precision", "§4.6", M),
    ("precision_decomp", "combat", "end-to-end px", "60.3", "—", "phase2/portability/combat_precision.py", "B6_precision", "§4.6", M),
    # PART C — corrigibility
    ("corrigibility", "combat", "crossing ID-switch CLOSED (ẑ→assoc)", "17", "—", "phase0/closed_loop_crossing.py", "C_corrigibility", "§5", M),
    ("corrigibility", "combat", "crossing ID-switch OPEN (feed-forward)", "11", "—", "phase0/closed_loop_crossing.py", "C_corrigibility", "§5", M),
    ("corrigibility", "combat", "crossing ID-switch GATED (precision)", "17", "—", "phase0/closed_loop_crossing.py", "C_corrigibility", "§5", M),
    ("corrigibility", "combat", "swap-vs-oracle rollout loss gap (flat dir)", "0.0000", "—", "phase2/portability/combat_swap_cost.py", "C_flatdir", "§5", M),
]

HEADER = ["property", "game", "metric", "value", "baseline", "source_script_or_npz", "figure_id", "paper_section", "status"]


def rows_for(fid):
    return [r for r in ROWS if r[6] == fid]


def emit():
    with open(os.path.join(R, "MEASUREMENTS.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(HEADER); w.writerows(ROWS)
    n_rr = sum(1 for r in ROWS if r[8] == RR)
    with open(os.path.join(R, "MEASUREMENTS.md"), "w") as f:
        f.write("# MEASUREMENTS — single source of truth\n\n")
        f.write(f"{len(ROWS)} rows · {len(ROWS)-n_rr} reused (`measured`) · {n_rr} fresh runs this session (`rerun`). "
                "Every number traces to a script or `.npz`; the paper cites this file.\n\n")
        f.write("| " + " | ".join(HEADER) + " |\n|" + "---|" * len(HEADER) + "\n")
        for r in ROWS:
            f.write("| " + " | ".join(str(x) for x in r) + " |\n")
    print(f"emitted MEASUREMENTS.csv/.md — {len(ROWS)} rows ({n_rr} rerun, {len(ROWS)-n_rr} measured)")


if __name__ == "__main__":
    emit()
