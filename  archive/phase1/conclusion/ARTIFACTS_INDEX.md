# Phase 1 — conclusion artifacts (for the paper)

Curated pointers to the key results/figures. Numbers live in the reports + `results/*.npz`; this is the map.
(Not a draft — a separate agent writes the paper from these.)

## Figures (in `figures/`)
- `game_rollout.gif` — the deployed PIXELS-ONLY model playing a full game, with **slot detection**
  (ball/paddle), **rollout trajectory prediction**, predicted brick clears, aim target, + legend. (headline demo)
- `slot_encoding.gif` — "what the model sees": bound entities + the live 5×32 slot latent.
- `gen1c_winsweep_pixelseed.gif` — pixels-only closed-loop keep-alive.
- `g2b_v2.1_control.gif` — brick capability in play (yellow brick-disappearance predictions).
- `gen2_stage0_energy.png` — the residual field energy map (brick band bright, entities dark).
- `architecture.html` — interactive live-architecture/data-health map (open in a browser).
- `bfo_scorecard_breakout_combined_pixelseed.md` — the BFO world-model scorecard (pixel-seed model).

## Headline results (the arc; full numbers in the reports)
| theme | result | report / data |
|---|---|---|
| binding + no-collapse | slots bind entities; std 0.083/0.047; pos R²1.00 | PHASE_A/B_REPORT.md |
| recipe (decorrelate·cover·condition) | wall/brick/english learned on a frozen core, compose (S0) | G2b_*, G3b_* reports |
| aiming necessity | NOT established (WM 0.05≈random; oracle 1.00) → localized to long-horizon slot-precision | G3b_AIMING_REPORT.md |
| BFO scorecard | game-agnostic world-model completeness instrument; base 4/13 enc+used | BFO_PROBING_REPORT.md, results/bfo_scorecard_breakout*.{md,json} |
| rung 1 — pixels-only binding ✅ | Transporter seed, identity appearance-free; spec 1.00/1.00, budget ~3px | GEN1c_FOLDIN_REPORT.md, results/gen1c_* |
| rung 2 — grid-free field | residual field (no grid/mask); bounce 0.91; factorization (slot-reliance 35×) | results/gen2_*; (write localized, precision-entangled) |
| rung 3 — emergent routing ✅ | field-gated coupling, no BALL_SLOT; functional argmax-on-ball ~91% | GEN3_ROUTING_REPORT.md, results/gen3_* |

## Reusable instruments / methodological contributions (paper-worthy in their own right)
- **decorrelate–cover–condition recipe** — make an averaged interaction necessary on a frozen core.
- **slot-reliance probe** — zero the slots → prediction must collapse (load-bearing vs decorative); baseline 33–35×.
- **functional vs ‖·‖ metric** — magnitude ≠ influence (the routing verdict flipped on this).
- **BFO scorecard** — decode×use, game-agnostic; swap the spec to compare games.
- **honest-negative discipline** — pre-registered gates, oracle/null controls; caught ~5 measurement confounds.

## Honest open items (state plainly in the paper)
- the entity→environment **write**: representable (0.774) but rollout-fidelity unmeasured, entangled with the
  slot-precision ceiling (deferred, cross-game).
- deployed-rollout integration of the gated residual coupling + de-privileging the initial occupancy:
  remaining close-out, entangled with the carried-field/write.
- everything is **Breakout** evidence → Phase 2 (portability) is the generalization claim.

## Detailed reports (in `phase1/`, not copied)
STATUS.md (living) · RESEARCH_LOG.md · RESEARCH_SUMMARY_2026-06-13.md · GENERALIZATION_ROADMAP.md ·
PHASE_A/B_REPORT.md · G1a/G1b/G2/G2b/G3b reports · GEN1_BINDING/GEN1c_FOLDIN/GEN3_ROUTING/BFO_PROBING/FOCUS_ATTENTION reports.
Raw arrays: `phase1/results/*.npz`, `*.json`.
