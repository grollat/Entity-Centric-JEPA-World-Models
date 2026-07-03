# G1b — keep-alive control (model as closed-loop MPC planner)

## Verdict: PARTIAL→PASS on competence; gate 3 N.A. (the task is CV-solvable, not a model failure)
The model **composes into a competent keep-alive controller** — it matches the tracker ceiling
(100%, **0 misses in 12 × 1500 ticks**) and beats random by the cap. But keep-alive in this regime is
**solvable by the constant-velocity planner** (CV also never misses), so it cannot isolate the model's
distinctive value (bounce prediction). The discriminating test must be one where *reaction cannot
substitute for prediction* — aiming (G3b), or a deliberately slowed paddle.

## Gates
| gate | target | result | status |
|---|---|---|---|
| 1 sanity (no-model) | tracker ≫ random; record realized conditional | tracker 4500 vs random 156 (29×); realized reach **7.7px/step**; catch tol **±18.5px** | ✅ |
| 2 beats random | model ≥ 10× random | survived 12/12 to cap (0 misses); 9.6× at cap (cap artifact, ∞ uncapped) | ✅ (substance) |
| 3 beats CV on ≥1-bounce subset | CI excludes 1 | **N.A.** — CV never misses (tie 1.00×); subset not separable | ⚠️ N.A. |
| 4 approaches tracker | ≥ 80% | **100%** (matches tracker) | ✅ |

## Why gate 3 is N.A. (the central G1b finding)
A no-model measurement: under control, **7.3%** of ball descents include a side-wall bounce before the
paddle (CV-breaking in principle). Yet CV **never misses** — with re-basing every step and the realized
**fast** paddle (12px held / 7.7px mean per step), CV simply **reacts after** the bounce and still
catches. **Prediction only beats reaction when the paddle is too slow to react late.** With a fast
reactive paddle, keep-alive does not require the world model. This is a property of the *task*, not a
deficiency of the model.

## The composition surprise (and the fix) — a first-class result
The first MPC (full-model: model predicts ball **and** paddle, random shooting over action sequences)
**FAILED** — model 106 ticks < random 156 < CV 150. Diagnosis (the spec's localization discipline):
the model predicts a **soft paddle** (~3.3px/step — its interval-start conditional from G1a), but
deployment **holds** the action for 3 ticks → realized 7.7–12px. The planner planned with a slow paddle
and **overshot**. This is exactly the composition surprise the spec warned of, and the same
stride-conditional mismatch from G1a, now biting in closed loop.
**Fix:** use the model for what it's actually good at — predicting **where the ball crosses the paddle
plane** (event-bounded rollout, including bounces — the §5 dynamics) — and move the paddle there with
**realized kinematics**, not the model's miscalibrated soft-paddle prediction. With this, the model
matches the tracker (0 misses). Deployment encoding was verified exact (ball err 0.3px, paddle 0.0px).

## Baseline discipline (stated explicitly, per spec)
- Actions fed **strided / interval-start** exactly as the planner deploys.
- Paddle reach is the **measured realized conditional** (7.7px/step, Gate 1), NOT an idealized
  full-speed paddle. The "12px held ideal" is reported only as a reference.
- Episodes: endless config (no win termination), 1 life, episode length = ticks until first miss.
- This is the same wrong-baseline discipline that corrected the G1a "29% attenuation" phantom.

## Artifacts
`results/g1b_output.txt` (gate table), `jepa/g1b_keepalive.py`. No retraining (protected
`entity_jepa_phaseB1_motion.pt`).

## Paddle-speed sweep (does a slower paddle make keep-alive discriminate? — NO)
To test whether forcing predictive control (slow paddle, so you can't react after a bounce) lets the
model beat CV, swept the action duty cycle (`act_ticks` of the 3-tick step):
| paddle | Gate 1 (task winnable?) | CV result | model vs CV |
|---|---|---|---|
| act=3 ~12px (fast) | ✅ tracker 29× random | never misses | tie |
| act=2 ~8px (mid)   | ✅ tracker 24× random | **never misses** | tie (1.00×) |
| act=1 ~4px (slow)  | ❌ tracker 1.2× random (collapses) | task unwinnable | N.A. |
**The discriminating band is empty.** CV is itself a reactive *re-basing* controller — its only flaw is
wrong pre-positioning on the 7.3% bounce-descents, but it re-observes every step and *corrects after the
bounce* whenever the paddle can still reach. The instant the paddle is too slow for CV to recover, it is
also too slow for the perfect-information tracker (task breaks). So there is no speed where prediction
beats reaction AND the task is winnable. **Keep-alive is a reaction task at every paddle speed.**

## Next (STOP and report per spec)
Keep-alive is competent but CV-solvable → it doesn't demonstrate the model's necessity. Two routes to
the discriminating test:
1. **G3b — aiming / brick-breaking** (spec's recommended next): plan to break bricks, scored vs the
   tracker, which **cannot aim** — exceeding it is the first behavior that *requires* the world model.
   (Needs G2 reward/event heads first — brick disappearance + reward, untested.)
2. **Slowed-paddle keep-alive** (optional): deploy at the model's native ~3.3px conditional so reaction
   is insufficient and prediction is forced — this would also make the full-model MPC self-consistent
   and could let the model beat CV on the bounce subset. Risk: may be too hard for all controllers.
