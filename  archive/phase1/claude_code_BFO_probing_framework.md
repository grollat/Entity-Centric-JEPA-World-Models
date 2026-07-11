# Claude Code — a general BFO-grounded probing framework + scorecard

## Goal
Build a **game-agnostic** probing framework that takes (a) a trained model's latent and (b) a
declarative **expected BFO model** of a game, runs the standard probe battery, and emits a
**scorecard organized by BFO category** (continuants, qualities, occurrents, participation, roles).
For Breakout we supply the expected model we mapped; for a new game you write a new spec and the same
engine + scorecard run unchanged.

## The core design rule (this is what makes it general)
**The probe ENGINE contains ZERO game-specific constants. ALL game knowledge lives in a declarative
SPEC** (the expected BFO model: the entities, their qualities, the events, and *how to read each from
ground truth*). The spec is the **yardstick we test against, NEVER a training signal** — the model is
trained with no BFO knowledge; this framework is purely post-hoc evaluation. Game-specific knowledge
in the spec is legitimate (it's the hypothesis being scored); game-specific knowledge in the engine is
not (it would make the framework non-portable).

## Files
- `jepa/bfo_probe.py` — the general engine + scorecard renderer (no game constants).
- `jepa/bfo_specs/breakout.py` — the Breakout expected-model spec (declarative; ground-truth accessors).
- Output: `results/bfo_scorecard_breakout.md` (human-readable) + `.json` (machine-readable).

## The SPEC schema (declarative; what the per-game file provides)
```
Continuant(name, kind="slot"|"field", locator,            # slot index, or field accessor
           gt_exists(state) -> bool | entity-id)
Quality(name, continuant, kind="continuous"|"categorical",
        gt(state) -> value, degenerate=False)             # mark degenerate-in-this-game (e.g. constant shape)
Occurrent(name, gt_active(state, events) -> bool,
          participants=[continuant names], temporal=True,
          gt_participant(state, events) -> location|id)
Role(name, realizer="action", gt_bearer(state) -> continuant name)
ExpectedModel(continuants=[...], qualities=[...], occurrents=[...], roles=[...])
```
Every `gt_*` reads the sim's privileged state (eval-only). The engine never looks at pixels' values or
screen regions — only the latent and the spec's ground-truth callbacks.

## The general probe ENGINE (one routine per BFO category; each = DECODE + BASELINE + USE-check)
For all: episode-disjoint train/eval split; a small probe (Ridge for continuous, logistic/MLP for
discrete); report raw metric, a baseline, and a normalized `(metric - baseline)/(ceiling - baseline)`
clipped to [0,1].

- **Continuant** — (a) identity persistence: temporal-continuity tracking swap-rate vs a
  random-assignment baseline; (b) existence decode (field continuants: per-cell occupancy decode).
  **USE:** ablate/perturb one continuant's slot → confirm only *its* predicted future changes
  (separability; reuse the specialization logic).
- **Quality** — decode quality q of entity e from **every** continuant's latent → an **inherence
  matrix**; report on-diagonal decode and the diagonal advantage (on-diag − best off-diag). High
  diagonal advantage = the quality properly inheres in its bearer. **USE:** perturb the latent along
  the decoded direction → the predictor's output shifts consistently. Skip `degenerate=True` qualities
  (report N/A-here, not pass/fail).
- **Occurrent** — (a) event decode F1/AP vs base rate; (b) temporal extent: 3-class
  pre/during/post. **USE:** rollout consequence — does the predicted state change enact the occurrent
  (velocity reversal at a bounce; field cell cleared at destruction)? Reuse the gate-4 rollout check.
- **Participation** — decode the participant identity/location at the occurrent vs a region-heuristic
  baseline. **USE:** ablate a participant's slot → the predicted occurrent probability drops.
- **Role** — decode the realizer (action) from each continuant's transition; the role inheres in the
  one with high action-decodability. **USE:** action counterfactual (hold state, vary action) →
  only the bearer's predicted future changes (reuse the G1a counterfactual).

Each probe returns a standard `ProbeResult(raw, baseline, ceiling, normalized, use_effect, status)`
where **status ∈ {ENCODED+USED, ENCODED (use weak), WEAK, ABSENT, N/A-degenerate}** by configurable
thresholds. Decode-alone ⇒ at most ENCODED; decode + passing USE ⇒ ENCODED+USED. (This is the
decodability-isn't-having guard: presence in a probe is not enough; the structure must be *used*.)

## The SCORECARD (the readable output)
A markdown report mirroring the BFO tree, e.g.:
```
BFO SCORECARD — Breakout (model: <ckpt>)   completeness: 11/14 encoded+used
─ CONTINUANTS            3/3 ✓
   ball   ENCODED+USED   id-persist 99.9% (base 50%) | sep ✓
   paddle ENCODED+USED   ...
   brick  ENCODED+USED   occ-decode R²0.98 | ...
─ QUALITIES
   ball.position   ENCODED+USED  R²0.87 (base 0.0) diag-adv 0.85 | use ✓
   ball.velocity   ENCODED+USED  R²0.48 ...
   paddle.shape    N/A-degenerate (constant in Breakout)
─ OCCURRENTS
   paddle_bounce   ENCODED+USED  F1 0.67 (base 0.05) | rollout ✓
   brick_destroy   WEAK          F1 0.24 (base 0.03) | rollout ✓  ← latent thin on this occurrent
   life_lost       ...
─ PARTICIPATION
   brick_destroy:{ball,brick}  ENCODED  cell-loc 3px | ablation ✓
─ ROLES
   effector        ENCODED+USED  action-decode paddle 0.92 / ball 0.04 | counterfactual ✓
```
Plus the machine-readable `.json` with every `ProbeResult`. Lead with the one-line completeness
summary; group by category with per-element status; include a legend. The point is a reviewer reads
the model's world-model completeness at a glance.

## The Breakout expected-model spec to fill in (`bfo_specs/breakout.py`)
- **Continuants:** ball (slot), paddle (slot), brick (field cell).
- **Qualities:** ball/paddle/brick → position; ball/paddle → velocity; entity-type (categorical,
  cross-type shape proxy); paddle.shape → `degenerate=True` (constant).
- **Occurrents:** paddle_bounce, wall_bounce, brick_destroy, life_lost (from sim events).
- **Participation:** brick_destroy → {ball, brick}; paddle_bounce → {ball, paddle}.
- **Roles:** effector (realizer=action, bearer=paddle).

## Do NOT
- NO game constants in the engine (no pixel values, no slot names hardcoded — read them from the spec).
- The spec is a YARDSTICK; do NOT use it as training supervision.
- Every score needs a BASELINE; every element needs a USE-check (decode alone ⇒ at most ENCODED).
- Mark degenerate-in-this-game probes N/A; do NOT score them as pass/fail.
- Episode-disjoint splits; report on RANDOM-policy data where specialization/inherence is judged.

## Why this is the right shape (and ports)
The engine + scorecard are game-agnostic; only the declarative spec changes per game. So the
**cross-game generalization test becomes**: write the new game's expected BFO model, run the *same*
framework on a model trained on that game with no BFO knowledge, and compare scorecards. "The same
BFO inventory is encoded+used in game 2" is the falsifiable generalization claim, and the scorecard
makes it a glance-level comparison rather than a pile of ad hoc numbers.

## Artifacts
`jepa/bfo_probe.py`, `jepa/bfo_specs/breakout.py`, `results/bfo_scorecard_breakout.{md,json}`, and a
short `BFO_PROBING_REPORT.md` noting what Breakout can/can't establish (occurrents thin; shape/role
structure degenerate here → cross-game).
