# Claude Code — Follow-up to the unification FAIL: churn-vs-centroid diagnostic + identity-pinning selector

## Why (what the unification report left open)
`PERCEPTION_FRONTEND_UNIFICATION_REPORT.md` reached **FAIL at Gate 1**: the variable-count fused seed binds
Breakout's ball at R² **+0.49** vs **+1.00** for both a precise fixed-count blob seed AND the Transporter —
so *variable-count tracking overhead*, not learned-vs-hand-built, breaks fixed-count binding. The report
attributes the +0.49 to **two** causes but does not separate them, and they have opposite implications:
- **(a) identity churn** — the ball's permanent track re-spawns and migrates between slots (recoverable
  *without* sub-pixel keypoints).
- **(b) centroid noise** — the tracker centroid is noisier than a precise keypoint (NOT recoverable without
  sub-pixel precision → the deferred learned-tracker build).

The decision "keep per-game seed (keyed on game identity — the scaffold) OR build the risky differentiable
tracker" skipped a cheaper, *general* middle path. This task (1) separates (a) from (b) with one cheap run,
then (2) — only if churn-dominated — tests an **identity-pinning selector** keyed on a *measured signal*
(track persistence / count stability), which is general by the adaptive-vision precedent (a rule on a
measured signal, not the game name) and would close the descaffolding ladder without the collapse-risk build.

---

# PART 1 — Diagnostic: split the +0.49 into churn vs centroid (do FIRST; decisive, cheap)

## Step 1 — Pin identities on Breakout and re-measure binding
Reuse `fused_gate1_breakout.py` and the existing `FusedFrontEnd` detections (do NOT change the detector).
In `mot_to_slots`, **disable re-spawn/migration for the diagnostic**: assign the fused detections to a
*fixed* slot layout by nearest-neighbor to the previous frame's slot positions (Hungarian on slot↔detection),
so a slot keeps its entity for the whole episode — i.e. force fixed-count identity stability on top of the
SAME (noisy) fused centroids. Re-measure ball-slot→ball R².

## Step 2 — Read the fork (pre-registered)
- **Churn-dominated:** pinned R² recovers to **≳ 0.90** (toward the +1.00 fixed-count reference). ⇒ the loss
  was identity instability, recoverable without sub-pixel. **Proceed to Part 2.**
- **Centroid-dominated:** pinned R² plateaus **≲ 0.80** (well short of +1.00 even with identity fixed). ⇒ the
  tracker centroid genuinely lacks the precision; pinning won't save it. **Stop. Bank:** the load-bearing
  factor is sub-pixel precision, the honest one-mechanism path is the learned variable-count tracker
  (deferred), and per-game seed stands for the right reason. No Part 2.
- Report the split explicitly (pinned R² vs the +0.49 unpinned and the +1.00 fixed-count reference).

---

# PART 2 — Identity-pinning selector (ONLY if Part 1 is churn-dominated)

## The mechanism (one front-end, measured-signal switch — NOT a per-game mode)
Add **track-maturity identity pinning** to the tracker (general, no game branch): a track that survives `W`
frames with stable association is *promoted* to a **pinned** slot — it locks its id→slot, and spawns are
suppressed in its neighborhood so it cannot be displaced or re-spawned. Transient tracks (age `< W`) compete
for the remaining slot budget as before. The switch reads a **measured signal** (track age / persistence),
so:
- Breakout/Pong (permanent cast) → the ball/paddle/opponent mature and lock → **fixed-count binding behavior
  falls out**, no game knowledge.
- Combat (mixed) → tanks mature and pin; the transient shell population stays variable-count → blob-MOT
  behavior preserved.

This is one mechanism that behaviorally subsumes fixed-count *where the data is stable* and stays flexible
*where it isn't* — the general version of "use the right regime," keyed on persistence, not game identity.
`W` and the promotion rule are set from the data (e.g. `W` ≈ the spawn-confirm horizon already in use), and
must be logged as a measured-signal threshold, not a per-game constant.

## Step 3 — Re-run the unification gates with pinning ON, same harness
- **Gate 1 (Breakout binding):** ball-slot→ball R² → target **≳ 0.95** (recover the fixed-count reference),
  separation restored.
- **Gate 2 (Breakout dynamics):** predictor beats CV 2.7–12× on ≥7/8 geometries (pinning must not hurt it).
- **Gate 3 (Pong still-opponent):** appearance channel still catches the still/slow opponent (the coverage
  half that already generalized).
- **Gate 4 (Pong separation):** decorrelated gaps `g ≥ +0.30` on ball/paddle/opponent.
- **Gate 5 (Combat no-regression):** pinning leaves blob-MOT-level tracking intact — tanks pin and hold,
  shells stay variable; reproduce ~the report's 99%/coverage and the VC binding (mover position R²+0.89).
- **Generality audit:** zero per-game branches; the pin switch is the measured persistence signal, logged.

## Step 4 — Decision (pre-registered)
- **All gates pass** ⇒ **ONE front-end with a measured-signal identity-pinning switch closes the
  descaffolding ladder.** Retire the per-game seed selection. Rewrite paper §2.2 to a single variable-count
  motion⊕appearance front-end whose identity-pinning recovers fixed-count binding precision when the cast is
  stable; report the +0.49→pinned ablation as the justification.
- **Pinning recovers Breakout but breaks Combat (or vice-versa)** ⇒ a measured-signal switch isn't enough;
  the trade is deeper than churn. Keep per-game seed, bank the precise boundary, learned tracker remains the
  one-mechanism path.

---

# Report — append to `PERCEPTION_FRONTEND_UNIFICATION_REPORT.md`
- **Part 1:** pinned-Breakout R² vs unpinned +0.49 vs fixed-count +1.00 → churn-vs-centroid verdict.
- **Part 2 (if run):** the five gates with pinning ON, fused-vs-reference, same evals; the persistence
  threshold `W` and how it was set; generality audit.
- **Updated decision:** ladder closed (one mechanism + measured switch) / sub-pixel is load-bearing (learned
  tracker deferred) — whichever the runs show.

# Do NOT
- Do NOT change the detector or centroid computation in Part 1 — the diagnostic must isolate identity from
  precision (same centroids, identity forced stable).
- Do NOT add a per-game branch — the pin switch keys on track persistence (a measured signal), or it isn't
  general.
- Do NOT build the differentiable/learned soft tracker here — that remains the separate deferred build.
- Do NOT skip Part 1 — if it's centroid-dominated, Part 2 is wasted and the learned tracker is the answer.

# Persist
Append to `PERCEPTION_FRONTEND_UNIFICATION_REPORT.md`; update `LEDGER.md`, `SEED_ROBUSTNESS_REPORT.md`,
memory. If Part 2 passes, mark the per-game-seed scaffold CLOSED and update paper §2.2.

# Why this is the right follow-up (one line)
The unification FAIL conflated identity churn (cheap, recoverable) with centroid precision (needs a learned
tracker); one pinned-identity run separates them, and if churn is the culprit, a persistence-keyed
identity-pin is a general (measured-signal) one-mechanism front-end that closes the ladder without the
collapse-risk differentiable build.
