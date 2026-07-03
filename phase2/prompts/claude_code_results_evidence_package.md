# Claude Code — Generate the complete results evidence package (figures + measurements for the paper)

## Goal
Produce **every figure and measurement** that demonstrates each property of the architecture (front-end +
world model), as a single, reproducible, paper-ready evidence package. The output is not prose — it is
**(a) a set of publication-quality figures, (b) one machine-readable measurements manifest that is the single
source of truth for every number, and (c) a figure index mapping each artifact to the property it proves and
the paper section it belongs to.** Reuse existing eval scripts / `.npz` / reports wherever the number already
exists; only re-run when it doesn't.

## Output contract (build these three things)
1. **`results/figures/`** — one PNG (+ PDF) per figure, all in ONE consistent matplotlib style (define a single
   `plotstyle.py`: font, palette, sizes — every figure imports it, so the set looks like one paper).
2. **`results/MEASUREMENTS.csv`** (+ a readable `.md` mirror) — every reported number as a row:
   `property, game, metric, value, baseline, source_script_or_npz, figure_id, paper_section, status(measured/rerun)`.
   This is the source of truth; the paper cites it, nobody retypes a number.
3. **`results/FIGURE_INDEX.md`** — for each figure: `id, title, what-property-it-proves, caption draft,
   source data, paper section`. Plus a **HEADLINE set** flag (the 6–8 money figures) vs the full appendix battery.

Discipline: every number must trace to a script or `.npz` (no hand-entered values); regenerate from existing
artifacts where possible; flag any number that needed a fresh run. Qualitative panels (overlays, filmstrips)
are figures too.

---

## PART A — Front-end evidence (Phase 0)
Sources: `phase0/` (`gate0_color.py`, `gate1.py`, `diag_coverage.py`, `gate2.py`, `gate2_breadth.py`,
`stage_p0.py`, `stage_3a.py`, `closed_loop_crossing.py`, the V1/V2 battery, `LEARNED_FRONTEND_REPORT.md`),
sims in `phase2/sim`, models `proposer.pt` / `associator.pt`.

**A1 — Colour opponency / magno–parvo split (M1).**
- Opponent-channel decomposition on a real frame: RGB → {L, RG, BY} + magno(motion) + parvo(chroma) panels.
- **Isoluminant dissociation** (the signature): magno response ≈ 0.0000 vs parvo response > 0 on an
  equal-luminance hue-only object — a bar with the two channels; and the magno colour-blindness check.

**A2 — Proposer: coverage + sub-pixel precision.**
- **Coverage** per game (bar, 95–100%) with spurious overlaid; the coverage **learning curve** over training.
- **Precision constructively** (the core claim "precision was never the wall"): oracle-ID binding R² per game
  (ball +0.97/+0.99) — and the **local-vs-global softmax** ablation (≈4–6px → sub-pixel).
- The conditional-probe decomposition (covered-only binding vs detection pixel-error) from `diag_coverage.py`.
- Qualitative: detection keypoints overlaid on frames, all 3 games.

**A3 — Foveal pose (M2).**
- Orientation decode R² (+0.85); the pose-read accuracy (1.1° at oracle) and the **failed reads** comparison
  (soft-luminance / 2nd-moment-axis / farthest-mass at 16–90°) — a bar showing why the proven read was needed.
- Rotation-conditioned **position invariance** (ROTATE→pos 0.05) — orientation doesn't leak into position.

**A4 — The learned associator (the core result).**
- **HEADLINE:** ball binding **+0.99 no-oracle** vs the hand-built persistence-pin **+0.49** (one bar that
  tells the whole story — learned association crosses the wall the pin couldn't).
- **Decorrelated separation** gaps (+0.62…+1.23) vs the +0.30 threshold (bar, confound-honest).
- **Crossing ID-switch 19%** vs blob-MOT **35–66%** (bar) — the identical-object wall.
- Variable-count **shells +0.97**; presence integrity (toggle → Δz = 0.0000).
- Training curves: cycle-consistency + contrastive re-id loss.
- Qualitative: slot-tracking filmstrip through a crossing (IDs preserved).

**A5 — Predictive-coding loop.**
- **P0 precheck:** ε mover-concentration **10.3×** vs Φ **3.1×**, Gini **0.79 vs 0.62**, conv1-vs-conv2 sweep
  (bar). Energy-map panel: ε bright on movers/collisions, dark on the static scene.
- **Field cancellation** ε/Φ = **0.23** (77%) — the entity-vs-field payoff.
- **Preserve-first:** binding preserved (+0.94/+0.96), 100% carried coverage, collapse-detector trace (quiet).

**A6 — The validation battery (the headline deliverable).**
- **V1 attribute-completeness** — per-game BFO scorecard table (position, identity, orientation, velocity,
  presence; encoded vs base) for Combat (full), Breakout, Pong.
- **V2 disentanglement matrices** — factor×attribute heatmaps with the diagonal-dominance score
  (Combat +0.92 appearance / +0.97 orientation), per game.
- **Cross-game generalization (the strongest framing):** the two held-out-game results
  (train-on-2 → test-on-held-out) — Breakout +0.98/100%/+0.90, Pong +1.00/100%/+0.99 — plotted **vs** the
  joint all-3 front-end (held-out ≈ joint = generalizes). This is the figure the whole front-end claim rests on.

---

## PART B — World-model evidence (Phase 1/2)
Sources: `phase1/jepa/` (`phaseb*.py` dynamics, `gen1c_foldin.py` binding, `g2b_coupling_percase.py` recipe),
`phase2/portability/` (`separation_gate.py`, `recipe_pong.py`, `seed_robustness/`, `combat_orientation_head.py`,
`combat_precision.py`, the `bfo_*` scripts), `phase2/results/*.npz`, `paper/figures/` (some already exist).

**B1 — Binding** (Breakout): ball-slot→ball **0.97** vs cross-attention **0.86** (decorrelated), the slot
diagonal heatmap.
**B2 — Dynamics:** predictor **bends at bounces, beats CV 2.7–12×** on 7/8 geometries (per-geometry bar +
the predicted-vs-CV trajectory overlay; `paper/figures/bounce_phaseB_multi.png` may exist — regenerate to style).
**B3 — The recipe:** brick coupling **0.26→0.81** one-step, rollout **11.9px < 18.5px** tolerance; english
**−0.24→+0.97**; the per-case distribution (the backwards-mode the mean hides).
**B4 — Pong cross-game:** perception by speed bin (motion seed misses the still opponent 94/124px; structural
recovers ~5px); decorrelated separation gaps; predicted-vs-realized rollout filmstrip.
**B5 — Combat orientation / efference:** the action→Δo head **+0.55 cosine** at turn onset vs CV (negative on
every band), per-band; the strided-rollout advantage (CV→0.46 vs head 0.73 at 4 steps).
**B6 — Precision decomposition:** oracle seed **1.8px** / detector **21.7px** / end-to-end **60.3px**
(the bar that localises the limit to perception, not the slot).
**B7 — BFO scorecards:** the three per-game scorecards as tables (Breakout, Pong, Combat).

---

## PART C — The corrigibility law (read-corrigible / identity-not)
Sources: `phase0/closed_loop_crossing.py`, the associator, the Combat sim (identical tanks), `softcolor.py`.
- **Loop amplifies identity error:** crossing ID-switch CLOSED (ẑ→association) **17%** vs OPEN (feed-forward)
  **11%** — the bar that proves feedback entrenches identity.
- **The flat-direction check:** loss gap between correct vs swapped assignment ≈ 0 on identical entities
  (a symmetry direction), and confidence uninformative there (the "confident swap").
- **The T3 knob (if run):** give the tanks distinct colours/speeds → crossing ID-switch drops and CLOSED stops
  hurting (identity becomes corrigible once the symmetry is broken).

---

## Headline set (flag these in FIGURE_INDEX as the money figures)
1. Associator: **+0.99 vs +0.49** (the wall crossed).  2. Cross-game **held-out ≈ joint** (generalizes).
3. V2 **disentanglement** matrices (+0.92/+0.97).  4. Predictive loop **ε 10× mover-concentration** + field
cancellation.  5. Crossing **19% vs 35–66%**.  6. Precision **1.8/21.7/60.3px** (limit = perception).
7. Corrigibility: **CLOSED 17% > OPEN 11%** (+ the T3 knob).  8. The architecture-at-a-glance dataflow figure.

## Requirements
- ONE plot style across every figure; colour-blind-safe palette; vector PDF + PNG.
- Every number in `MEASUREMENTS.csv` traces to a script/`.npz`; mark `measured` vs `rerun`.
- Where a figure already exists in `paper/figures/`, regenerate it to the common style (don't leave mismatched).
- Don't fabricate or re-run a passing gate you can read from a report/`.npz` — reuse it, cite the source.
- Produce `FIGURE_INDEX.md` with a draft caption per figure and its paper section, so the write-up is mechanical.

## Persist
`results/figures/`, `results/MEASUREMENTS.{csv,md}`, `results/FIGURE_INDEX.md`, `results/plotstyle.py`. Update
`LEDGER.md` and memory with the manifest location. Report: count of figures by part, which numbers were rerun
vs reused, and any property still missing a measurement (the gap list).
