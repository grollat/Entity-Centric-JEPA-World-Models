# Claude Code — UNIFY: one `full_architecture/`, retrain all games, standing non-regression

## Why (the problem this solves)
Phase 5 exposed a **unification debt**: the world model has silently *forked* across phases. Breakout (phase 1)
built an explicit **field module** (`jepa/residual_field.py`, occupancy 0.998, ablation-verified load-bearing) to
separate a dense static field from movers; the Space-Invaders rewrite (`si_world.py`) **dropped** it (SI's
background is empty, so it wasn't needed); Pac-Man copied `si_world.py` verbatim and failed on its dense
wall+pellet field. Likewise the orientation channel exists for Combat but was omitted from the generic
controller state, and M1's magno/parvo split feeds the *detector* but not the world-model *binder*. **The
consequence: we cannot trust the Phase-4 "generalizes across the ladder" claim, because each game was effectively
running a different architecture.** This task ends that.

## Goal
Create **`full_architecture/`** — the ONE canonical implementation of the entire architecture with *all*
improvements folded in — such that every game runs on the *same code*, differing ONLY in `(sim, action set,
reward)`. Then **retrain and revalidate all four games through it**, prove no regression, and stand up a
**standing non-regression + per-phase snapshot** process so a fork can never silently happen again.

## `full_architecture/` — the single source of truth
**The authoritative component list is the two reference PDFs I maintain:** `paper/perceptor_reference.tex`
(Parts I–II — perception + world model) and `paper/planner_reference.tex` (Part III — planner). **`full_architecture/`
must implement EVERY module those docs describe** — the docs are the spec *and* the documentation of the full
architecture. The checklist below is that module list made explicit; if a module is in a PDF it must be in the
code, and if you add a capability to the code you add it to the PDF (see the sync rule).

**Perception (perceptor ref, Part I — all six modules, none optional):**
1. **M1 colour opponency (\S colour):** RGB → luminance `L` + chroma opponents `RG`, `BY`; **magno** channel =
   luminance motion `|∂ₜL|` (colour-blind); **parvo** channel = chromatic magnitude `√(RG²+BY²)` (sustained
   appearance) — colour is a first-class identity cue (a blue ghost vs a blue wall, coloured Mario sprites), and
   the isoluminance property must hold (parvo sees what magno can't).
2. **The proposer:** dense sub-pixel keypoints (local spatial-softmax), a **presence** head (peak sharpness), an
   **appearance embedding `e`**, transport-reconstruction + motion∪chroma **coverage** loss.
3. **M2 foveal pose / orientation:** proto-object second-moment tensor, injected **additively** into the slot,
   present only where a game needs it.
4. **The learned associator (identity over time) — MISSING from my earlier draft:** motion-primary affinity,
   CV-prediction + learned residual, **Sinkhorn**(train)/Hungarian(infer) assignment, presence-gated births/
   deaths, the **cumulative-motion gate that rejects static field** (a brick never translates), supervised by
   **cycle-consistency + contrastive re-id**.
5. **The predictive-coding residual loop — ALSO missing:** `ε = Φ − g(ẑ)` (surprise), which the **binder reads
   instead of raw pixels**; the corrigibility law (`ε→binder` yes, `ẑ→identity` no). This is the standing
   surprise signal (bottom-up attention) as well as the binder's input.
6. **Foveal attention:** magno periphery (lossy on slow chroma objects by design) + **parvo fovea recovery** on
   demand; attention-by-role replaces identity-by-tracking; top-down selection.
- **Field/slot separation (world model, perceptor ref Part II gated-coupling — the piece SI dropped):** the
  explicit **field module** (Breakout's residual/occupancy field `ρ = O ⊕ pose`), so a dense static field
  (bricks, walls, pellet grid) is an occupancy FIELD while movers become SLOTS. **Slots bind from the magno/
  motion channel; the static field from the parvo/occupancy channel** — the M1 split doing the field/slot job.
- **World model:** the EntityJEPA binder (position-indexed read, now over the **M1 channels + the predictive
  residual ε**, not raw grayscale) + relational predictor + action-conditioned binding (efference) + variable-
  count slots (`e_∅`) + the orientation head where needed.
- **Planner (planner ref, Part III):** perceived value $V$; the counterfactual short-horizon reward objective;
  the **learned multi-channel value** (mixture-of-reward-experts) + **horizon-truncated AWR policy**; the
  **orientation-complete generic state** (effector heading + per-slot relative bearing).
- **Per-game config = ONLY** the sim, the action set, and the reward. Everything else is shared.

## GOVERNING RULES
- **One code path:** no `si_world.py` / `pac_world.py` / per-game model forks. If a game needs a capability, it
  lives in `full_architecture/` and is inert when unused (e.g. orientation ≈constant on lateral games; the field
  module ≈empty on black-background games). Test by grep: no game name may appear on the model path except in the
  config.
- **Perception-only** (unchanged) and **no hand constants / measured-not-hand-set** (unchanged).
- **Additive — but only VALIDATED capabilities (per the module audit, do not resurrect failures):** the rule is
  "no *validated* capability is silently dropped," NOT "re-implement everything." Every module was audited
  🟢/🟡/🔴:
  - 🟢 **GREEN — reinstate as working:** M1 colour opponency; the field module (RUNG-2 closed, pixels-only,
    ENCODED+USED — with the deferred *write/erase-rollout-fidelity* caveat, which Pac-Man's pellet-eating will
    re-expose); perceived value $V$ **MC only**.
  - 🟡 **AMBER — reinstate WITH the documented scope:** proposer (sub-pixel yes, but spurious on static
    structure until the field path cleans it); the associator (feed-forward re-id yes; **identity-through-crossing
    NOT solved, `ẑ`→association is a proven regression — keep association feed-forward**); the predictive-coding
    ε-loop (the *true* `ε=Φ−g(ẑ)` is validated to preserve binding + cancel the field — NOT the masked-motion SI
    surprise; but preserve-first only, not an improvement, must not drive identity); M2 orientation (pixel *read*
    + efference head yes; orientation-in-world-model-state buys prediction nothing); efference (mechanism yes,
    prediction-quality unproven); counterfactual objective (signal yes; candidate enumeration is oracle — de-
    scaffold to proposer detections); multi-channel value (controller yes; "emergent disentanglement" is bimodal
    clustering, the *horizon* is the lever); AWR (**multi-channel/horizon-truncated variant only** — the one-step
    scalar AWR was a 0% fail).
  - 🔴 **RED — do NOT reinstate as working (document as open problems, not modules):** perceived **velocity
    decode** (22% descending, shelved); **value-equivalent rollout** (representation not dynamics on SI — deferred
    to a genuine-motion game); **perceived-TD value** (collapses); **identity-through-crossing re-ID** (open wall);
    **`ẑ`→association**.
- **⚠️ The front-end SEED is a known-hard, previously-FAILED unification target:** the `FusedFrontEnd` one-seed-
  for-all-games attempt flunked Breakout binding (+0.49 vs +1.00) and the **per-game seed was retained**. Unify
  the world model + field module + planner (safe); do NOT assume one perception seed works for all games — keep
  the per-game seed unless a fresh test says otherwise.
- **Code ↔ docs stay in sync:** the perceptor + planner reference PDFs *are* the documentation of the full
  architecture. `full_architecture/` implements exactly what they describe; any capability added to the code is
  added to the docs (and recompiled), and any module in the docs must exist in the code. A completeness check
  (every doc module ↦ a code component) is part of FA.1.

## Build — cheapest-first, stop at the first red.
**FA.0 — Baseline snapshot (before touching anything).** Write the non-reg harness `full_architecture/nonreg.py`
that runs the CURRENT (still-forked) code on all four games and emits a scorecard per game: BFO continuant R²,
occurrent± AUC (base), controller WIN% vs random, and a grep-clean check. This is the **"before" baseline** every
later number must meet or beat. (Include a `field_module_present` column — it will read *no* for the SI-lineage.)

**FA.1 — Unify into `full_architecture/`.** Fold the scattered components (above) into one codebase. Reinstate the
field module, the **learned associator**, and the **predictive-coding residual loop** as standing infra; route the
binder over the M1 channels + the residual ε (magno→slots, occupancy→field), not raw grayscale; include the
orientation head + orientation-complete state. Delete/deprecate the per-game model forks. **Completeness check
(the trust-preserving step):** produce a table mapping **every module in `perceptor_reference.tex` +
`planner_reference.tex` → its `full_architecture/` component**, and flag any doc module with no code home (those
are the silently-dropped capabilities). Grep-clean: no game-specific code on the model path beyond the config.

**FA.2 — Retrain all four games through the unified architecture + non-reg.** Train the SAME code on each of
pong / breakout / combat / space_invaders (own checkpoints, identical code). Re-run `nonreg.py`.
*PASS iff:* every game **meets or beats its FA.0 baseline** on BFO + WIN% (explain any delta honestly), the
field module is now present for all, and the harness is grep-clean. This scorecard is the **trust artifact**: the
generalization claim now rests on one verifiable code path.
> Note: per-game weights on one code is the bar here. A single shared-backbone model trained jointly on all games
> (true cross-game transfer, the roadmap goal) is the STRETCH — attempt it if FA.2 is green, but do not gate on it.

> **⚠️ FA.2 AUDIT (2026-07-02) — the first cut PASSED on a weak bar; fix these before trusting it.**
> - **Report AND gate the honest dynamics.** The scorecard gated only on continuant R² + slot-std and omitted the
>   rollout number. Continuant R²=1.00 is a **clean-background ceiling** (position-conditioned binding → position
>   is trivially recoverable when the entity dominates the patch; the *same* binder gives R²≈0 on Pac-Man's dense
>   field). The discriminating metric is **rollout-vs-CV**, and the first cut *lost to constant-velocity overall*
>   (m/CV 1.18× breakout / 4.6× combat / 98× SI / 95086× pong; it only beat CV at junctions). Put rollout-vs-CV
>   (overall + junction) IN the table and gate on it; also gate **effector agency** (Combat was 0.17, hidden by a
>   PASS that only checked continuant+slot-std).
> - **Stop conflating two systems.** The WIN% came from the OLD `nonreg_allgames.gstate()` = **oracle entity
>   slots**, not the unified world model, and `field_module?` was a **hardcoded dict**. That column validated
>   nothing about the unification. Measure `field_module?` (ablation/grep), and connect the controller (below).

**FA.2.5 — the NO-ORACLE, controller-connected, end-to-end non-reg (HARD GATE before any next game).**
Unify the **controller** into `full_architecture/` and run the whole ladder with **zero oracle on the deployed
path**. The entire chain — perception (proposer on M1) → binder **seed from the proposer's detections** (not
`g.info` role-slots) → world model → multi-channel value → horizon-AWR controller → action — must be
perception-only, on every game. De-scaffold the counterfactual objective's candidate set to proposer detections
(the audit's flagged debt). `g.info()` is permitted **only** inside an eval-only, clearly-separated
`groundtruth()` used to *score* the BFO labels — never feeding the model/controller.
*PASS iff:* (a) **grep-clean end-to-end for ALL games** — no `g.info()`/sim-config anywhere on the
perception→WM→value→controller path (not just the SI controller); (b) every game **plays above the random floor
with the perception-only controller**, reporting the honest gap vs the oracle-controller baseline (a drop is
expected and fine — it's the real number); (c) continuants decode from the **perceived-seed** binding (expect
lower than the oracle-seed 1.00 — that's honest); (d) the scorecard reports rollout-vs-CV + agency per (FA.2
audit). **Do NOT advance to the next game until the ladder passes with no oracle.**

**FA.3 — Pac-Man rejoins (only after FA.2.5 is green).** With the field module reinstated, re-run P5.0 on the
unified architecture (this is also the P5.0 field/slot fix). Note the first FA.2 attempt found the field module
**alone did not fix** Pac-Man's dense-field latent collapse (std 0.067) — so this is where the deferred 🟡
pieces (the **predictive-ε loop / motion-gated binding**) are most likely required; treat them as the candidate
fix, not an afterthought. If it passes BFO (perceived-seed, rollout-vs-CV, no oracle), Pac-Man joins the non-reg.

## Standing process (the durable outcome the user wants)
- `full_architecture/` **always holds the latest full architecture** with every improvement.
- **The non-reg is NO-ORACLE and end-to-end.** The scorecard runs the perception-only controller (not oracle
  gstate) and reports, per game: **controller WIN% vs random**, **rollout-vs-CV (overall + junction)**, **effector
  agency**, continuant R² (**perceived-seed**), slot-std, a **measured** `field_module?`, and a whole-path
  grep-clean. `g.info()` appears only in the eval-only `groundtruth()` label scorer. A weak-bar PASS (continuant
  + slot-std only) is not acceptable — gate on dynamics + agency too.
- **Every architecture change re-runs the non-reg across all phases** before it is considered done — a fork, a
  dropped capability, an oracle leak, or a rollout that loses to CV shows up immediately vs the baseline.
- **Snapshot** the per-game scorecard + a play GIF into **each phase's final-results folder** (e.g.
  `phaseN/results/nonreg_snapshot/<date>/`), tagged with the architecture version. Old phases are **not**
  reverse-snapshotted; each phase gets snapshots from the unification date forward.
- **Keep the documentation live:** any architecture change updates `perceptor_reference.tex` / `planner_reference.tex`
  (and recompiles the PDFs) in the same pass — the PDFs are the canonical documentation of `full_architecture/`,
  so they never drift from the code.

## Persist
`full_architecture/` + `FULL_ARCHITECTURE.md` (the canonical component map + the "capabilities are additive"
rule) + `nonreg.py` + the FA.0-vs-FA.2 comparison table + per-phase snapshots. Update memory and the paper (the
generalization claim is now "one architecture, verified by non-reg," with the field-module regression documented
as *why* unification was needed). **Headline if it lands:** a single canonical architecture that every game runs
unchanged, with a standing non-regression that makes the cross-game claim trustworthy — no more silent forks.
