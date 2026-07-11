# Claude Code — PHASE 4 Stage 3: value + optimistic closed-loop controller (the model plays SI)

## Framing (read first)
Space Invaders is the **cleanest closed-loop controller case yet**: aiming is **vertical** (the bullet goes
straight up), so the open-loop precision wall that capped Combat **does not exist here**. Transplant the
Phase-3 recipe directly — a win-probability value $V(s)$ + an **optimistic, act-biased, self-correcting**
closed-loop controller. Two reframes from Phase 3 govern this stage:
- **Precision is not the wall; the controller is.** Do NOT build precise occurrent-forecasting for control.
  The deployable controller fires when *roughly* aligned under the target and corrects each frame.
- **Collision occurrents (bullet→alien, bomb→ship) are a BFO/rollout scorecard item, NOT a controller
  blocker.** Validate them by rollout for the scorecard; the controller never needs them precise.

## Part A — the value $V(s)$
**Value state = the field gist ⊕ the foveated slots** (this is the prerequisite the controller's danger
estimate needs):
- **Field gist (moving-$\rho$):** the formation's collective state — distance-to-bottom, extent, count/
  speed-up. This is the "how dangerous is the formation" signal; build it as the moving-$\rho$ occupancy
  (the $O\oplus$pose factorization), not per-alien.
- **Foveated slots (objective roles, identity-free):** the **foveated target** = `shoot_target(g)` (the alien
  above the ship — the one a vertical shot hits) and the **foveated threat** = `dodge_target(g)` (nearest
  incoming bomb), plus ship (effector) and bullet, from `phase4/foveal_precheck.py` / `si_world.py:_slots`.
**Train** with the Phase-3 recipe: **stop-grad TD bootstrap (mandatory)**, MC-before-TD, on **exploratory
data so $V$ sees losing states** (formation reaching the bottom; ship hit) — not just competent play.
Clock-robust (include score/time context if a latent-only $V$ is a weak game-winner predictor — the Pong
Markov lesson).
**Value gates (Phase-3):** (1) $V$ predicts win/lose above base rate, AUC + calibration, and sharpens toward
the end (clock-hardened: AUC at matched game-time, decisive>close); (2) not collapsed (std across states);
(3) the swing $\delta_t$ lands on pivotal events (a hit, a near-bottom escape) above a random baseline.

## Part B — the optimistic closed-loop controller (centred on the foveated target)
A reactive policy reading the value state, **no per-step rollout**, re-deciding every frame from the observed
state:
- **Aim:** move LEFT/RIGHT to bring the ship under the **foveated target** (`shoot_target`); **FIRE when
  roughly aligned** within a *permissive* horizontal tolerance — vertical aiming means rough alignment is
  enough, and a miss is corrected next frame. (Optimistic act prior: fire because you're roughly lined up,
  not because a rollout confirms a kill.)
- **Dodge:** when the **foveated threat** (`dodge_target`) is on a collision course, step off its column —
  re-evaluated each frame from the observed bomb position.
- **Arbitration:** dodge dominates fire when a threat is imminent (survival first), else advance the
  target; value $V$ / its swing breaks ties (which target column maximises win-prob — e.g. clear a column to
  slow the formation).
- **Act-biased, commitment, NO laziness.** Permissive firing threshold (anti-passivity — the Phase-3
  failure was a frozen controller); hysteresis so it doesn't dither between targets; **do NOT add a
  deadband/energy-laziness term** (it amplifies passivity — the Phase-3 lesson).
**Controller gates:** plays a winning game — clears the formation / survives — **well above a reactive floor**;
report win-rate, fires%, got-hit, and the **mis-focus rate** (the foveated target/threat being wrong), which
is load-bearing (a controller is only as good as its focus). Contrast against: the dodging-only baseline
(~69% from Stage 0) and random.

## Part C — BFO scorecard (the evaluation deliverable)
- **Continuants:** ship, bullet, bombs, shields; the **formation as a field** (occupancy decode); the
  **foveated aliens** (presence = *currently attended*, not alive).
- **Qualities:** ship/bullet/bomb position; formation extent + distance-to-bottom; shield occupancy.
- **Occurrents (validated by ROLLOUT, not single-frame decode):** alien destroyed, player hit, formation
  step-down, shield erosion. Report these for the scorecard; they are not controller inputs.
- **Participations:** bullet+alien→destroy; bomb+shield→erode; bomb+ship→lose.

## Discipline
- Transplant the Phase-3 closed-loop controller code/recipe (`combat_planner.py` optimistic-controller path);
  do not re-derive. Zero game-specific code on the model path (sim + value terminal only).
- Foveated target/threat = the geometric roles (identity-free, already de-risked); the value/controller act
  on roles, never per-alien identity.
- No precision rabbit hole: SI's vertical aiming sidesteps it; occurrents are rollout/BFO, not control.
- Cheapest-first: get $V$ predicting + the controller firing-and-dodging before the full BFO sweep.

## Persist
`phase4/` (reads phase0/1/2 infra) + update `PHASE4_REPORT.md`: the value gates, the controller win-rate /
fires% / got-hit / mis-focus vs the dodging + random baselines, and the BFO scorecard. Update `LEDGER.md`,
`RESEARCH_PLAN.md`, memory. Headline if it lands: **the model plays Space Invaders** — the second game played
by the full stack, via a value + optimistic closed-loop controller acting on goal-foveated targets, the
cleanest "model plays" case (no precision wall) — which, with Combat, is the games-ladder play result Section 1
closes on.
