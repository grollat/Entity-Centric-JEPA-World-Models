# Claude Code — Combat build-8: general orientation (CV-baseline relational predictor, no special head)

## Why
Build-7's action→Δo head solves Combat's onset but bakes in a **game-specific assumption** — "rotation
depends only on the action" — which is exactly the scaffold the project forbids in the model path (it is
blind to entity-entity rotation: collisions, contact, torque). The general mechanism keeps orientation
**in the relational predictor** (so world-caused rotation is captured by the MHSA over slots) and resolves
the smooth-vs-onset tension that defeated build-6b by predicting the **deviation from a constant-velocity
baseline** rather than the absolute next state. Test: can the relational predictor *alone* match the head's
onset result? Two informative outcomes (below) — both land on a general architecture.

## The change (small, principled)
Make CV an **explicit baseline** in the predictor and predict the deviation, zero-initialized:
\[ \hat\vz_{t+1} \;=\; \vz_t + (\vz_t-\vz_{t-1}) \;+\; \mathrm{residual}(\text{slots},a),\qquad \mathrm{residual}\big|_{\text{init}}=0. \]
(The predictor already soft-targets velocity via the `incr` loss; this hard-bakes it, so the residual is
the deviation-from-CV.) Applies to the whole slot $\vz$ uniformly (position and the in-state orientation).
- **Keep orientation in $\vz$ (relational)** — do NOT use the separate action-only head for this test. The
  residual is computed by the MHSA over slots *and* the action, so it can express self-caused (action) AND
  world-caused (relational) deviations without assuming which.
- **Keep** the orientation normalization (unit direction $[\cos2\theta,\sin2\theta]\cdot$NORM\_A + aniso
  floor — banked necessary) and the soft belief routing (no oracle).
- **Onset/action weighting stays but is now SAFE:** weight the residual loss by the action-onset
  ($w=1+\beta\,\mathbb{1}[\text{rotate-action}]$, the noise-free indicator). It can be aggressive without
  harming smooth frames, because the CV baseline already nails them (target residual $\approx0$ there) —
  that is the whole point: the baseline removes the trade that β was failing to balance.
- *Detail to watch:* linear-tensor CV ($\vo_t+(\vo_t-\vo_{t-1})$) approximates constant angular velocity
  for small steps but drifts off the NORM\_A circle for large $\Delta\theta$; renormalize the orientation
  channel to NORM\_A after the CV step, or use proper angular CV (rotate the $2\theta$-tensor by the last
  $\Delta(2\theta)$) if the rollout shows orientation drift.

## Gates
- **Onset (the headline):** Δo-direction agreement vs CV at turn-onset, per seed band — does relational-
  alone **match the head** ($+0.55$ cosine, 4/4 bands, gate-insensitive)?
- **Aggregate:** ties CV within ~0.02 (the CV baseline should make this hold ~by construction — smooth
  frames are the baseline).
- **Multi-step rollout (the real value test):** feed the action sequence; orientation rollout error vs CV
  over the horizon. CV compounds the pre-turn angular velocity through the turn; the model should anticipate
  and stay bounded → clear separation here (where the 1-step aggregate is uninformative).
- **No-regression (REQUIRED):** the CV baseline is a general predictor change, so re-verify the **closed
  games' dynamics** — Breakout/Pong predictor still beats CV at bounces / models the opponent (G-pred), and
  ori$=\varnothing$ games are otherwise unaffected.

## Decision (pre-registered)
- **Relational-alone matches the head at onset + ties aggregate + beats CV on rollout + no-reg holds** ⇒
  **the general mechanism works.** Drop the special head; Combat's onset capability is solved by a
  game-general architecture that also handles relational rotation for free. Retire the "relational predictor
  can't do it" lesson. (Best case — in-thesis.)
- **Relational-alone does NOT match the head at onset** (the high-dimensional residual drowns the sparse
  action→Δθ signal — the dilution risk) ⇒ the head's decoupling is genuinely necessary; **keep it as an
  additive efference-copy module** (CV-baseline relational for world-caused rotation + head for self-caused),
  and report the dilution finding (a real result about relational predictors and sparse action signals).
  Still general — two modules — and the head is now correctly framed as the self-caused term, not the whole
  orientation predictor.

## Do NOT
- No "rotation = action" assumption anywhere in the model path; the residual + action input lets the data
  decide self- vs world-caused.
- Weights from pixel ori / action only — never the oracle θ.
- Report onset AND aggregate AND multi-step rollout, per band; re-run the closed-game G-pred no-reg.
- Architecture changes limited to the CV baseline + residual (+ removing the head for the test); phase-1
  regression intact.

## Persist
`results/combat_general_ori.npz`: per-band onset & aggregate Δo-direction vs CV (relational-alone vs the
build-7 head), multi-step rollout orientation error vs CV, closed-game G-pred no-reg, the CV-baseline detail
used. Update `SEED_ROBUSTNESS_REPORT.md`, `LEDGER.md`, `PHASE3_COMBAT_PLAN.md`, memory.

## Transferable result
Either a **game-general orientation architecture** — relational predictor with a CV-baseline deviation
residual, capturing smooth extrapolation, self-caused (action) and world-caused (relational) rotation in one
mechanism, no per-game head — or a precise, banked finding that a sparse action→pose signal must be
decoupled into an efference-copy module that sits additively alongside the relational (world-caused) term.
Both are general; the experiment decides one vs two modules, and removes the "rotation = action" scaffold
either way.
