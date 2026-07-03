# Claude Code — G3b CAPSTONE: aiming MPC (the necessity test)

## Where this sits (and what "done" means)
Every component the necessity test needs is now individually validated:
- ball–wall bounce (base motion model),
- ball–brick bounce + MUTABLE field (G2b v2.1; gate-4 trajectory within ±18.5px catch tol),
- ball–paddle ENGLISH (g3b_english; offset→vx corr 0.97, holds at the edges),
- a VERIFIED non-empty bounce-required target band (gate 0).
This capstone integrates them and runs the actual necessity test. **Passing = the working JEPA agent.**
Per the ordering decision (2026-06-11): after this comes the GENERALIZATION ladder, then — LAST — the
sample-efficiency curve. Do NOT jump to efficiency from here.

## Locked decisions (do NOT relitigate)
1. **Combined model = base predictor + TWO injections**, masked to DISJOINT regions: brick-occupancy
   (`jepa/g2b_v2.1.pt`) over the brick region, paddle-english (`jepa/g3b_english.pt`) over the paddle
   region. Disjoint masks → they compose without interference. Predictor stays **FROZEN**; only the
   two injection modules are active.
2. **Internal state only for planning.** The planner rolls the combined model with its MUTABLE brick
   field + english-conditioned paddle bounce. NO true grid and NO true english fed to the planner
   (the rejected G2 shortcut — it would hide whether the model represents these). True state is
   eval-only (scoring success).
3. **Planner = MPC over the PADDLE OFFSET** (the english control): for a chosen target, search paddle
   offsets (and launch timing if applicable), roll the combined model K steps with the mutable field,
   score by predicted break of the TARGET cell, execute the best. Reuse `jepa/phaseb_rollout.py` +
   the `g1b_keepalive` MPC machinery.
4. **Necessity judged on the bounce-required band** (gate 0): targets reachable only via ≥1 bounce.

## STAGE GATE S0 — composition no-regression (front-loaded, cheap, BEFORE the MPC)
Combining two injections can regress either capability or the core. BEFORE building the planner,
verify the COMBINED model on held data and PRE-REGISTER:
- **brick** (vs g2b_v2.1 standalone): present-bounce ≈ 0.79 and gate-4 trajectory ≈ within catch tol;
- **english** (vs g3b_english standalone): offset→vx corr ≈ 0.97 including the edge quartile;
- **core gate 1**: out-of-region (neither brick nor paddle) ‖Δ‖ ≈ 0.
If either capability regresses, **STOP and fix composition first** — otherwise an aiming failure
mis-localizes to "planning" when it's a composition bug. This is the cheapest, highest-leverage gate
in the build.

## Baselines (necessity = WM-MPC beats reaction on the band)
- **REACTIVE** (fair "everything but planning"): paddle-under-ball + constant-velocity extrapolation,
  no target-directed english planning. Scored vs the DATA conditional, not an idealized ceiling.
- **RANDOM**: floor.
- **ORACLE-MODEL planner** (the disambiguator): identical MPC rolling the TRUE SIM → planning-capability
  ceiling. Separates "can't plan" from "plans but trajectory too imprecise." Given the gate-4 precision
  ceiling (81% single-bounce → ~66% two-bounce) plus the mild edge-english under-prediction (slope 0.28
  vs 0.36), precision WILL cap absolute hit-rate and must be measurable as distinct from planning.

## Gates (per-case distributions, split by #bounces required — never pooled means)
| gate | definition | reading |
|---|---|---|
| S0 composition | brick + english + core preserved on combined model | must pass before the MPC |
| 1 NECESSITY (decisive) | WM-MPC hit-rate on bounce-required band vs REACTIVE | WM ≫ reactive ⇒ necessity established |
| 2 planning vs precision | WM-MPC vs ORACLE-MODEL, by #bounces | WM≈oracle ⇒ planning works, residual gap is precision; WM≪oracle ⇒ planning itself fails |
| 3 honesty | planner used internal state only; no grid/english leaked | assert in code + report |

## Reading the result (pre-registered — localize, don't let one cause absorb another)
- **WM beats reactive on a non-empty band ⇒ NECESSITY ESTABLISHED**, even at a modest absolute
  hit-rate (~66% expected at 2 bounces). The claim is "reaction can't, model can" — not "perfect."
- **WM ≪ ORACLE-MODEL ⇒ the slot-precision ceiling** (0.79 / 81% / ~12px, + edge-english
  under-prediction) is the limiter → reconnect the SHELVED velocity-precision thread, and ONLY then.
- **WM ties reactive ⇒** band empty (gate 0 should have caught) or planning broken (read gate 2).

## Persist (per-step — the gate-4 lesson; scalars weren't enough)
Save per EPISODE to `results/g3b_aiming.npz`: target cell, #bounces required, planned paddle-offset
sequence, the model's **predicted ball trajectory (xy per step)** AND the **realized true trajectory
(xy per step)**, hit/miss, which brick actually broke, and the baseline outcomes. So the
predicted-vs-true path through each bounce is reviewable directly.

## Do NOT
- Do NOT feed the true grid or true english to the planner — internal state only (rejected shortcut).
- Do NOT judge necessity on direct-hit targets (reaction-solvable; the keep-alive trap).
- Do NOT report hit-rates as pooled means — per-case, split by #bounces required.
- Do NOT proceed to the sample-efficiency curve. GENERALIZATION (GENERALIZATION_ROADMAP.md) comes
  first per the 2026-06-11 ordering decision; this only completes the working agent.

## Transferable result this run banks
Necessity proven by routed multi-bounce aiming at a chosen target, against a fair reactive baseline on
a verified-non-empty discriminating band, with planning-capability separated from trajectory-precision
by an oracle-model planner — and the agent plans using a model **assembled from independently-validated,
composable interaction modules** (wall / brick / english), masked to disjoint regions. That composition
is itself a result: the entity-centric dynamics extend by *adding masked, frozen-core conditioning
modules*, not by retraining the core.
