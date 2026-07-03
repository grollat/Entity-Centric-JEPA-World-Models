# Claude Code — Unify the perception front-end: one variable-count motion⊕appearance seed across all games

## Why (the scaffold being removed)
Today the seed front-end is selected **by game**: Breakout/Pong use the learned Transporter
(`seed_candidates.py` / `transporter_pong.pt`, channel C2); Combat uses the explicit variable-count
blob-MOT (`combat_blob_mot.py`). Selection-by-game is a generalization violation by the project's own
standard — the adaptive-vision rung established that a rule in the perception path is acceptable **only if
it keys on a measured, game-general signal, never on game identity.** There is currently no general
selector and no proof one front-end covers all three games. This task removes that scaffold by testing a
**single** front-end on all three.

## The hypothesis (why unification is structurally available)
- The two front-ends already rest on the **same grounded priors**: motion-locates (magno / C0),
  appearance-delimits (parvo / C1, proto-object region-grow), persistence/tracking. Transporter is the
  *learned, fixed-count* instantiation; blob-MOT the *explicit, variable-count* one.
- **Variable-count subsumes fixed-count:** a constant cast is a variable cast that never spawns/dies.
- The thing Pong actually needed — catching the still/slow opponent that motion-only missed (94/124px),
  recovered by the structural/active-sensing channels — is the **appearance channel the fused front-end
  already has** (`combat_appearance_mot.py`). So the capability Pong requires is present; the only open
  question is whether the explicit tracker **matches the learned Transporter's binding/precision** on the
  fixed-count games.

## What is under test
ONE front-end = fused **motion ⊕ appearance**, variable-count, exposing the existing seed interface so it is
a drop-in for `SeedCandidates`:
```
frame-diff blobs (magno)  ⊕  bright/structure region-grow (parvo, still-object)
   → fused candidate list → CV + gated Hungarian tracker → variable-count tracks
   → mot_to_slots → the SAME conditional binder → the SAME frozen relational core
```
Fixed-count games (Breakout/Pong) are the degenerate case: the track count is simply stable with no births.
**No game-specific selection anywhere in the path.**

---

# PRECISE STEPS (in order; stop at the first failing gate)

## Step 0 — Build the single fused front-end module; remove the constants, don't relocate them (CRITICAL)
Refactor `combat_blob_mot.py` + `combat_appearance_mot.py` into one `FusedFrontEnd` with both channels,
returning the `mot_to_slots`-compatible per-frame `[(id, (x,y), size)]`. The **structure is the fixed prior**
— magno/parvo split, region-grow, CV+Hungarian tracking, spawn-confirm do NOT change. Only the ~8 scalar
constants are in question, and they are Combat-tuned today (`thr=40`, `WALL_LEVEL=150`, region `tol=0.18`,
`tank_region=10`, `gate=11`, `kill_tank=16`, `kill_shell=2`, `decay=0.85`). If they stay hard-coded the
scaffold just moves into the detector and unification is fake. Classify and handle them in three kinds:

- **(a) Image-statistics params** — `WALL_LEVEL/θ_bg`, region `tol/τ`, the size split `tank_region/ρ`,
  frame-diff `thr/θ_d`. **Self-calibrate from per-frame statistics** (preferred — this matches the
  adaptive-vision precedent: a rule on a measured signal beats a learned-on-one-game constant). Concretely:
  `θ_bg` ← Otsu / the histogram mode separating field from entities; `θ_d` ← from the inter-frame difference
  distribution (e.g. a robust multiple of its MAD); `τ` ← local intensity spread, not 0.18; `ρ` ← the valley
  of a 1-D two-component GMM on the candidate-size distribution, not a literal pixel count.
- **(b) Dynamics params** — association `gate`, `kill_tank/kill_shell`, `decay`. Tie to the **estimated
  motion scale**, not constants: `gate ≈ c · median‖q_t − q_{t−1}‖`; kill thresholds to the measured
  despawn-vs-occlusion rate. (These encode velocity/persistence priors, so deriving them from observed
  motion is what keeps them general.)
- **(c) Residual free knobs** that resist calibration (e.g. `α`, `confirm`, `min_move`) — if any remain,
  set them by **gradient-free optimization (CMA-ES / ES / Bayesian search) against a LABEL-FREE downstream
  objective**: the JEPA multi-step prediction error + the decorrelated separation gap (the seed exists to
  serve the world model, so that is the honest target). **Optimize jointly across all three games with one
  game HELD OUT** — anything fit on a single game re-learns the per-game scaffold; the held-out game is the
  generality test.

**Do NOT use a differentiable relaxation / learned soft tracker here** (soft-threshold + Sinkhorn
association + soft presence, backprop end-to-end). It is the "proper" learned front-end but it reintroduces
the soft-attention collapse fixed point the position-indexed read was built to avoid, and it is a separate
research build — note it as future work, do not do it in this task.

- **No-regression sanity:** on Combat, the calibrated `FusedFrontEnd` must reproduce blob-MOT's numbers
  (~84% tanks / ~86% shells) — i.e. self-calibration recovers the hand-tuned operating point, not degrades
  it. Document every derived threshold and confirm the SAME code path runs on all three games with **zero
  per-game branches or constants.**

## Step 1 — Breakout binding gate (head-to-head vs Transporter)
Seed the binder from `FusedFrontEnd` and rerun the Breakout binding eval (`gen1c_foldin.py` /
`gen1_binding.py`), on **decorrelated** data.
- **Target:** reproduce ball-slot → ball ≈ **0.97** / paddle ≈ 0.12 (the Transporter result). Report the
  fused-vs-Transporter diagonal side by side on the identical eval.

## Step 2 — Breakout dynamics gate
With the fused seed feeding `bind`, rerun the predictor dynamics eval (`phaseb.py` / `phaseb_eval.py`).
- **Target:** predictor bends at bounces and beats constant-velocity by **2.7–12× on 7/8 geometries**
  (the banked result). Report per-geometry CV ratios, fused vs Transporter.

## Step 3 — Pong still-opponent perception gate (the decisive channel test)
Run `FusedFrontEnd` on Pong and report **perception error by speed bin** (the `seed_robustness` stratified
eval). Motion-only missed the still/slow opponent at 94/124px; the C1/C2 Transporter channels recovered it
to ~5px.
- **Target:** the fused front-end's **appearance channel** catches the still/slow opponent (≲ a few px,
  comparable to C2). If motion dominates and the still opponent is lost, the appearance channel is
  mis-weighted — fix the fusion, do not special-case Pong.

## Step 4 — Pong separation gate (decorrelated, confound-robust)
Rerun `separation_gate.py` on the fused-seeded Pong model, **decorrelated** (the opponent-tracks-ball
confound makes correlated diagonals meaningless).
- **Target:** ball / paddle / opponent separation gap `g ≥ +0.30` (Transporter got **+0.83 / +0.72 /
  +0.72**). Report the gaps fused vs Transporter.

## Step 5 — Apples-to-apples comparison + decision
Add `FusedFrontEnd` as a candidate alongside C0/C1/C2 in the `seed_robustness` harness
(`run_candidates.py` / `decorrelation_check.py` / `make_report.py`) so all are scored on the **same** eval.
Pre-committed decision:
- **All gates pass (binding, dynamics, still-opponent, separation, within tolerance of Transporter)** ⇒
  **ONE front-end across all three games.** The Transporter becomes an optional *learned instance* of the
  same priors, or retires. Update paper §2.2 to present a single variable-count motion⊕appearance front-end
  with fixed-count as the degenerate case; drop the per-game framing.
- **Still-opponent OR precision/binding fails** ⇒ the **learned detector is load-bearing** for that game —
  report *why* (a real finding: e.g. region-grow can't resolve a thin paddle, or learned keypoints give
  sub-pixel precision the blob centroid can't). Keep honest scoping; do not hide it behind a per-game switch.

---

# GATES (pre-committed)
1. **Breakout binding** — ball→ball within ~0.03 of Transporter's 0.97, paddle still separated.
2. **Breakout dynamics** — beats CV on ≥7/8 geometries, ratios within tolerance of 2.7–12×.
3. **Pong still-opponent** — appearance channel catches still/slow opponent (≲ few px).
4. **Pong separation** — decorrelated gaps `g ≥ +0.30` on all three entities.
5. **Combat no-regression** — refactored `FusedFrontEnd` reproduces blob-MOT (~84/86%).
6. **Generality audit** — confirm zero per-game branches / constants in the front-end path; every threshold
   is either self-calibrated from per-frame statistics or motion-scale-derived (and logged), and any
   optimized knob was fit cross-game with a held-out game (no single-game fit).

# The asymmetry to decide explicitly
Learned (Transporter) vs hand-built (explicit tracker). The strongest general claim is **one mechanism**. If
the explicit tracker passes all gates, it *is* the one mechanism and the learned keypoints are no longer
load-bearing. If it fails only on precision, consider a **learned variable-count tracker** (one mechanism,
still general) rather than reverting to per-game selection.

# Report — `PERCEPTION_FRONTEND_UNIFICATION_REPORT.md`
- Verdict PASS/PARTIAL/FAIL + which gate.
- Fused-vs-Transporter side by side on every gate (binding diagonal, per-geometry CV ratios, perception-by-
  speed-bin, separation gaps), all on the identical eval.
- The list of image-derived thresholds replacing the old Combat constants (the generality audit).
- Combat no-regression numbers.
- Decision: one front-end, or learned-detector-load-bearing-and-why.

# Do NOT
- Do NOT retrain the encoder or change the binder / relational core (this is a front-end swap only).
- Do NOT change the front-end *structure* (magno/parvo, region-grow, tracker) — only the scalar constants
  are in scope; replace them with calibration, don't redesign the mechanism.
- Do NOT introduce any per-game threshold, branch, or constant — that relocates the scaffold instead of
  removing it. Thresholds come from a general signal estimated per frame (or cross-game-held-out optimized).
- Do NOT fit any parameter on a single game (it re-learns the scaffold), and do NOT build a differentiable /
  learned soft tracker here (collapse risk; separate future build).
- Do NOT special-case Pong's still opponent — it must fall out of the appearance channel.
- Do NOT claim unification from Combat-only or a single game; all three on the same harness or it doesn't
  count.

# Persist
`PERCEPTION_FRONTEND_UNIFICATION_REPORT.md`; update `SEED_ROBUSTNESS_REPORT.md`, `LEDGER.md`, and memory.
If PASS, update paper `§2.2` (single front-end, fixed-count degenerate) and note the Transporter's new
status; if the explicit tracker wins, mark the per-game-seed scaffold CLOSED on the descaffolding ladder.

# Why this is the right build (one line)
Selection-by-game is the last per-game scaffold in perception; the fused variable-count front-end already
carries the channel Pong needed and subsumes fixed-count, so proving it reproduces the Breakout/Pong binding,
dynamics, and separation gates collapses three game-specific seeds into one general mechanism — or tells us
precisely why a learned detector is still load-bearing.
