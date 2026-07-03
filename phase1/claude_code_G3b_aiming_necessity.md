# Claude Code — G3b: AIMING, the necessity test (does the world model enable planning reaction can't?)

## Why this is THE test (and what "done" means)
Necessity ≠ prediction accuracy (lesson #10). Keep-alive (G1b) was **reaction-solvable** — constant
velocity re-bases after each bounce, so a perfect predictor was never *necessary*; the discriminating
band was EMPTY. Aiming at a **chosen** brick that the ball can only reach by being **routed** (≥1
wall bounce) is the task reaction provably cannot fake: the path is committed at launch/early, so a
reactive agent with no target-directed foresight cannot select it. The brick-collision capability is
now real at the rollout level (G2b v2.1 gate 4: occupancy-dependent, mutable, within catch tol), so
aiming is finally an **honest** necessity test — the model plans with its OWN internal brick field,
not an externally-fed grid (the rejected G2 shortcut). **Passing G3b = the working JEPA agent.** Per
the ordering decision (2026-06-11), after this comes GENERALIZATION (the scaffold-removal ladder),
then — last — the sample-efficiency curve. Do NOT jump to efficiency from here.

## Locked decisions (do NOT relitigate)
1. **Task:** each episode specifies a TARGET brick (cell). Success = the ball breaks the **specified**
   target (not any brick). Plan paddle action(s) so the ball's trajectory reaches it.
2. **Internal state only.** The world-model planner plans by rolling the JEPA forward with its MUTABLE
   brick field — NO true grid fed to the planner. The true grid is **eval-only** (scoring success).
   Feeding the grid is the rejected shortcut; it would hide whether the model represents bricks.
3. **Planner = MPC** over candidate action sequences (launch position/angle + control): roll the model
   K steps with the mutable field, score by predicted break of the TARGET cell, execute the best.
   Reuse `jepa/phaseb_rollout.py` + the `g1b_keepalive` MPC machinery; reuse the v2.1 field-conditioned
   predictor `jepa/g2b_v2.1.pt`.
4. **Necessity is judged on a DISCRIMINATING BAND** — targets that REQUIRE foresight (reachable only
   via ≥1 bounce). Direct-line targets are the CONTROL (both planners solve); bounce-required targets
   are the TEST (only a model that anticipates bounces can route to them).

## CHEAP PRECHECK — committed BEFORE the run (the G1b empty-band lesson)
Keep-alive was moot because reaction solved every case. Do NOT repeat that. Before the full run,
characterize targets by #bounces-to-reach and PRE-REGISTER:
- **direct targets:** the REACTIVE baseline (paddle-under-ball, straight-up launch) hits them → control
  band non-empty;
- **bounce-required targets:** the reactive baseline CANNOT hit the *specified* one → test band
  non-empty.
If reaction can route to any target (band empty), **STOP and escalate the task** — aiming isn't
discriminating and the run is wasted. Report the band sizes per #bounces.

## Baselines (necessity = WM planner beats reaction on the band)
- **REACTIVE** (the fair "everything but planning" agent): paddle-under-ball + constant-velocity
  extrapolation, no target-directed bounce planning. Score it against the DATA conditional, not an
  idealized ceiling (G1a discipline).
- **RANDOM**: floor.
- **ORACLE-MODEL planner** (the disambiguator): identical MPC but rolling the TRUE SIM instead of the
  JEPA → the planning-capability ceiling. This separates "can't plan" from "plans but trajectory too
  imprecise." Critical given gate 4: single-bounce trajectory is 81% within catch tol → ~66% over 2
  bounces, so precision will bite and must be measurable as distinct from planning.

## Gates (per-case distributions, split by #bounces required — never pooled means)
| gate | definition | reading |
|---|---|---|
| 0 band non-empty (precheck) | reactive hits direct, misses bounce-required specified targets | must pass or the test is moot |
| 1 NECESSITY (decisive) | WM-planner hit-rate on the bounce-required band vs REACTIVE | WM ≫ reactive ⇒ necessity established |
| 2 planning vs precision | WM-planner vs ORACLE-MODEL planner, by #bounces | WM≈oracle ⇒ planning works, residual gap is precision; WM≪oracle ⇒ planning itself fails |
| 3 honesty | planner used internal field only; no grid leaked | assert in code + report |

## Reading the result (pre-registered — localize, don't let one cause absorb another, lesson #12)
- **WM beats reactive on a non-empty band ⇒ NECESSITY ESTABLISHED**, even if absolute hit-rate is
  precision-limited (~66% at 2 bounces is fine). The claim is "reaction can't, model can" — NOT "model
  is perfect."
- **WM ties reactive** ⇒ either the band was empty (precheck should have caught) or the model can't
  plan; read gate 2.
- **WM ≪ ORACLE-MODEL** ⇒ the limiter is the **slot-precision ceiling** (0.79 one-step / 81%
  single-bounce / ~12px), NOT a brick/planning failure → this is the cue to reconnect the SHELVED
  velocity-precision thread (the localization), and ONLY then.

## Persist (the gate-4 lesson — scalars weren't enough)
Save per-EPISODE to `results/g3b_aiming.npz`: target cell, #bounces required, planned action
sequence, the model's **predicted ball trajectory (xy per step)** AND the **realized true trajectory
(xy per step)**, hit/miss, which brick actually broke, and the baseline outcomes. So the
predicted-vs-true path THROUGH each bounce is reviewable directly (gate 4 saved only per-case
scalars — do not repeat that).

## Do NOT
- Do NOT feed the true brick grid to the planner — internal mutable field only (rejected shortcut).
- Do NOT judge necessity on direct-hit targets (reaction-solvable; the keep-alive trap).
- Do NOT report hit-rates as pooled means — per-case, split by #bounces required.
- Do NOT proceed to the sample-efficiency curve after G3b. GENERALIZATION (GENERALIZATION_ROADMAP.md)
  comes first per the 2026-06-11 ordering decision; G3b only completes the working agent.

## Transferable result this run banks
Necessity is proven by a task reaction cannot fake (routed multi-bounce aiming at a chosen target),
measured against a fair reactive baseline on a VERIFIED-non-empty discriminating band, with
planning-capability separated from trajectory-precision by an oracle-model planner — so a shortfall
is correctly localized to planning vs precision rather than blamed on the world model wholesale.
