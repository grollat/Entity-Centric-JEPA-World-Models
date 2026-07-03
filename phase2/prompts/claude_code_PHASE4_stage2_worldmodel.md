# Claude Code — PHASE 4 Stage 2: the world model over the foveal hybrid (+ the focus-recovery gate)

## Context & the reframe (read first)
Stage 1 is done: the formation is a FIELD (decided from data), the front-end retrain fixed bomb-coverage,
the anti-scaffold check passed (detection is motion-driven, colours not load-bearing). The *open* issue: a
unified 4-game proposer **regressed the slow chroma-salient continuants** (Breakout paddle 100→70%, Pong
opponent 84→74%) — and we currently carry a two-checkpoint interim.

**The reframe that governs this stage (do not chase uniform coverage):** that regression is *not* a tuning
bug, and parameter tweaks won't fix it. Demanding **uniform coverage** from a fixed-budget feed-forward
detector forces a dense-field-vs-isolated-continuant trade-off — the trade-off *is* the bug. The missing
mechanism is **dynamic focus**: peripheral coverage is *supposed* to be lossy (like human peripheral acuity),
and full accuracy is recovered by **foveating the task-relevant object on demand**. So Stage 2 builds the
world model over the foveal hybrid AND first proves the focus-recovery claim — which, if it holds, dissolves
the "regression" (it was the periphery doing its job, not a deficiency) and reframes the unification goal from
"uniform coverage everywhere" to "good gist + reliable focus everywhere."

## Part A — Finalize the foveal hybrid representation
- **Coarse field (gist):** the formation as a *moving* occupancy — the Stage-1 precheck showed it factorizes
  as static occupancy $O$ ⊕ a 3-scalar global pose; build it as a **motion-generalization of the gated
  coupling $\rho$**, not a bespoke module.
- **A few goal-foveated slots (heuristic-first):** a small fixed slot budget allocated to **objective-defined
  roles** (the target alien above the ship; the nearest incoming bomb) — geometric roles, not a hand-coded
  row index. (The *learned* attention policy M4 is Stage 3, driven by the value/objective; here use the
  heuristic to de-risk.)

## Part B — The focus-recovery gate (cheapest-first; settles the Stage-1 regression)
Before the big train, run the decisive perception test on the **unified front-end** (the one that
"regressed"), across games (not just SI):
- Take the slow continuants that dropped — **Pong opponent, Breakout paddle, SI target alien** — and point
  the heuristic fovea at each (objective role = "the entity I'd act on"). Measure coverage/binding **when
  foveated** vs **when peripheral**.
- **PASS:** foveating recovers them to ~full (opponent → ~84%+/binding restored, paddle → ~100%) — i.e. the
  peripheral number was benign and focus recovers on demand. ⇒ the regression dissolves, **one unified
  front-end is correct** (lossy periphery + foveal recovery), and the two-checkpoint interim can retire.
- **FAIL:** focus *cannot* recover a slow continuant even when pointed at it ⇒ a genuine deeper gap (not the
  periphery doing its job); stop and re-diagnose before the world model.
This is the experiment that proves (or refutes) the reframe. Report the foveated-vs-peripheral table per game.

## Part C — The world model (the core Stage-2 build)
With no game-specific code on the model path:
- **Data:** an SI episode generator + a foveated-slot dataset (field occupancy + the heuristic-foveated slots
  + actions), matching the `combat_vc_ori` dataset format.
- **Train** an EntityJEPA on the **`combat_vc_ori.py` recipe** (stop-grad slot-JEPA target, ~20–30 min):
  - **Formation collective motion** predicted from the field — coordinated translate / step-down / speed-up
    as it depletes (the new dynamic-field test vs Breakout's static field).
  - **Foveated slots** roll forward as ordinary entities (target alien, bomb), via the binder + relational
    predictor.
  - **Interactions** as counterfactual couplings: bullet→alien (destroy), bomb→shield (erode), bomb→ship
    (lose).
- **Moving-field coupling:** the field read $r_k=\mathrm{read}(\rho,\vp_k)$ must track the *translating*
  formation (the $O$ ⊕ pose factorization). Cheapest precheck first: does static-$\rho$ + a pose offset
  suffice, or is a dynamic extension needed?

## Gates
1. **Focus-recovery (Part B):** foveating recovers the regressed slow continuants across games (the reframe
   proven; unification debt dissolved). *This gates the rest.*
2. **Dynamics:** the predictor beats constant-velocity on the formation step and the projectile collisions.
3. **Moving field:** the field representation tracks the translating/depleting formation; occupancy decodes.
4. **No-regression:** Breakout/Pong/Combat world-model dynamics unaffected (closed-game G-pred holds).

## Discipline
- Zero game-specific code on the model path (sim + value terminal only).
- Heuristic focus now; learned M4 attention policy is Stage 3 (objective-driven).
- Pose OFF (axis-aligned, degenerate-not-removed); no per-alien identity.
- Cheapest-first: the focus-recovery gate (B) and the moving-field precheck before the full train.
- Validate occurrents (alien destroyed, player hit, step-down) by **rollout**, not single-frame decode.

## Persist
`phase4/` (reads phase0/1/2 infra, no forking) + update `PHASE4_REPORT.md`: the focus-recovery table
(the reframe result — does it dissolve the regression?), the world-model dynamics/moving-field numbers, the
no-regression check. Update `LEDGER.md`, memory. If Part B passes, bank the headline: **the slow-continuant
"regression" was lossy-periphery-by-design, recovered by focus — one unified front-end stands, and dynamic
focus is the general resolution of the coverage trade-off** (the thing that will also matter for texture-rich
Section 2). Then the SI world model + moving field is the Phase-4 dynamics result.
