# Claude Code — STEP 3: reachability-gated recruitment + goal-arbitration control (the failsafe). Existing games first, Pac-Man last.

**Role split:** this is the spec; you implement. This is the STEP-3 pivot after the STEP 1+2 negative. It replaces
the two things that failed and keeps what worked, then tests the arbitration controller that was designed for exactly
this wall. Cheapest-first, existing games protected at every step, Pac-Man last. All in `subgoal_value/` — no
shared-code change until the non-reg gate passes.

## What STEP 1+2 established (the starting point)
- POSITIVE, keep: sub-goal potential shaping robustly UN-COLLAPSES the value and HELPS the collapse-prone games —
  **SI 47→83%**, Combat 49→61%.
- NEGATIVE, fix: it fails the hard non-reg gate. (1) The recruitment gate used VALUE STATISTICS (std/corr/R²), which
  cannot separate pong (std 0.018, wins 100% — fine) from Combat (std 0.022 — broken); pong leaks a sub-goal on
  1/3 seeds. (2) Once a sub-goal lands on a game whose policy is already good, **AWR crashes it** — finite-horizon
  truncation leaves a boundary term so the advantage is not exactly PBRS-invariant, and AWR's `exp(A/β)` exponentiates
  that residual (pure shaping dents pong 100→73; the non-potential predictive credit + a poor fast-ball forward model
  crashes it →0). Conclusion: **value-statistic recruitment + AWR is not robustly non-regressive.**

## The two changes (and the design logic)
Recruitment and runtime arbitration are the SAME "no-progress" signal on two clocks. Use BOTH: recruitment PLACES the
goals; runtime arbitration is the FAILSAFE that makes the system robust to an imperfect gate.

**(A) Reachability-gated recruitment (build-time) — replaces the value-statistic gate.** Recruit a sub-goal for a
pre-reward state-cluster ONLY if the flat/teacher policy does NOT reach reward from that region within the horizon —
i.e., only where direct progress toward the final goal is unavailable. This signal is available at build time (the
demonstrations carry outcomes/rewards): score each candidate cluster by reward-reachability / discounted reward-to-go
under the flat policy; recruit only the LOW-reachability (barren) clusters. Prediction: **pong recruits ≈0** (flat
policy reaches reward everywhere), Combat recruits few/soft, Pac-Man several. Factor "no progress" into recruitment,
as intended — no value-std gate.

**(B) Goal-arbitration control (runtime) — the failsafe, and it drops AWR.** Order the recruited goals by
distance-to-final-reward (the final reward goal on top; recruited sub-goals below). Each frame, from the top: is there
an action that yields immediate progress toward this goal? — a 1-step lookahead (does any action raise `Φ_goal`, via
the world model / Φ gradient). Take the highest goal with progress; act toward it (the action maximizing its 1-step
Φ increase). Descend only if none; re-ascend next frame as higher goals open. **No AWR, no value-maximization —
arbitrate by progress.** `break-off→close→aim→fire` should EMERGE from greedy descent+re-ascent, no search.
- **Why it is a failsafe:** even if recruitment leaks a sub-goal onto pong, the top goal (reach reward) always has
  progress there → the controller never descends → the leaked sub-goal is never activated → **pong is inert by
  construction**, independent of the gate. And by arbitrating on progress instead of an exponentiated advantage, it
  sidesteps the AWR fragility that crashed STEP 1+2 entirely.

Keep general: the GOALS stay discovered and the PROGRESS TEST stays model-based — both learned/game-agnostic. The
fixed arbitration STRUCTURE is a general biological mechanism (basal-ganglia disinhibitory selection of the
highest-priority actionable option), not game-specific hand-coding — the same class as the foveal system / field
module. No game name, no hand-coded goal on the model path.

## GOVERNING RULES
- **No hand constants** (cluster count, σ, horizons, reachability threshold, rollout K, progress-ε — measured/swept).
- **One code path**, additive, flag-off ≡ today's model bit-identical.
- Mechanism tests on the clean/ORACLE state (isolates the controller); perceived is E2 + later.
- **All-existing-games non-reg after every change**; the dense games must stay at their STEP-0 baseline.

## STEP 3a — Reachability-gated recruitment.
Swap the value-statistic gate for the reward-reachability gate above. Report **sub-goals recruited per game** (target:
pong≈0, Combat few, SI few, breakout≈0). *Check:* does the reachability gate keep pong out where the value-std gate
could not? Report the reachability score that separates them (pong high, Combat low).

## STEP 3b — Goal-arbitration controller vs the AWR baseline (the decisive test).
Build the runtime arbitration controller (A + B). On the existing games (oracle state), compare, per game, three
controllers: flat AWR value-policy (baseline) · sub-goal AWR (the STEP-1+2 thing) · **goal-arbitration** (new).
Report win% + whether the plan is legible/sequential. **Re-run the all-existing-games non-reg.**
*Falsifiable predictions:*
- **Dense games inert:** pong/breakout/SI under arbitration = STEP-0 baseline (the failsafe holds — no regression,
  unlike the AWR sub-goal controller that crashed pong).
- **Functional where AWR collapsed:** Combat (and SI) under arbitration ≥ the flat baseline, ideally beating the AWR
  sub-goal controller — because arbitration acts by progress, not a collapsed scalar value.
- Report honestly if either fails.

## STEP 4 — Fixed E2 precision control.
Re-run E2 (flat controller on the PERCEIVED state + true heading, eval-only) with **3 seeds**, and DEBUG the earlier
below-random result (18% < random 25% ⇒ a broken run). Only then compare the precision gap to the capacity gap.

## STEP 5 — Pac-Man (LAST; the decisive discrete-chunk venue). Only after 3a/3b pass on the existing games.
Integrate Pac-Man into the controller harness (its controller is in `phase5`, not `nonreg_allgames.ADAPT` — the gap
that errored before). Run reachability-gated recruitment + arbitration on Pac-Man. Prediction: recruitment yields
**discrete** sub-goals (silhouette ≫ Combat's continuum 0.28), and arbitration switches crisply among
approach-pellet / flee-ghost / hunt-after-power-pellet. Then run the **all-5 non-reg**.

## VISUALIZE THE PLAN (required — the payoff of arbitration).
Combat and especially Pac-Man: an overlay GIF per frame with the ACTIVE goal (arbitration read-out), the goal
potentials, and the action — so one WATCHES the descend/re-ascend (and Pac-Man's approach↔flee↔hunt switching). Plus
a timeline plot. Legible sequential plan = it works; thrashing = it doesn't (report which).

## Stopping condition + what to watch
This is the **make-or-break for the value/planner-side Combat hypothesis.** Clean pass — arbitration inert on the
dense games AND functional where AWR collapsed — is the headline ("control by goal-arbitration beats control by
scalar value when reward is sparse"). Clean fail — arbitration doesn't beat the flat baseline, or isn't inert —
means the sub-goal/planner direction is explored and Combat-perceived is bounded by perception + the ~62% game
ceiling, not the value architecture (a legitimate documented result). Either way it closes the thread.
**WATCH:** the 1-step progress test depends on the forward model — the same fast-ball weakness that crashed the
predictive credit could bite Combat's shells and Pong's ball; verify the per-goal progress test's forward-model
quality (a bad progress test makes the failsafe misfire).

## Persist
`subgoal_value/REPORT.md`: 3a sub-goals recruited per game + the reachability separation, 3b the three-controller
table + all-games non-reg (before/after), E2 (3 seeds), the Pac-Man discrete-chunk result, and the plan visualizations.
Sync `paper/full_architecture_reference.tex` (Planner: reachability-gated recruitment + goal-arbitration, the
ablation, the plan viz) + memory ([[artificial-basal-ganglia-value]]). Honest outcomes are results; every shared
change carries its all-games non-reg table.
