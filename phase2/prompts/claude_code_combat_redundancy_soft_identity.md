# Claude Code — Combat build-3: soft identity + belief-routed action (redundancy, and fix the agency-blindness)

## Why
The swap-cost test dissolved the blocker: scene prediction is **exactly permutation-equivariant**
(residual 0.0000), so an identity-swap costs the rollout nothing except **action→slot routing**, which is
bounded small and transient. But that same test exposed a real defect: the predictor is **agency-blind** —
trained on the 56%-correct hard seed, it learned to ignore the action and predicts ~zero motion under
*both* true-action and NOOP (1.83px each). So the in-thesis solve is **redundancy, not re-ID**: stop
hard-committing identity, route the action by a **soft belief**, and retrain so the model finally *uses*
agency. Two-for-one — swap-tolerance AND an action-conditioned model. This is efference copy
(action→perception), and it scales to the many-object future far better than per-object appearance re-ID.

## What to build
1. **Soft identity belief `P(slot = player)`.** Per frame, over a trailing window, score each dynamic slot
   by its **action↔motion** agreement — the banked general agency form **action→(translation, rotation)**
   (rotation = pixel shape-moment Δθ where it helps; translation where the tank moves). `P(slot=player) =
   softmax_slots(windowed agency score)`. It's a **belief, not a commit**: when two tanks cross and motion
   is ambiguous the scores converge → the belief **flattens**; after they separate, evidence re-accumulates
   → it **re-sharpens**. Recovery is emergent from this update, not a separate module. Shells won't score
   on steering-action correlation (ballistic), so the belief concentrates on the player tank by itself.
2. **Belief-routed action injection.** Replace the hard `add[:, effector_slot] = a` with the soft
   `add[:, s] += P(s=player) · a` over slots. Confident belief ⇒ ≈ hard routing; ambiguous ⇒ spread.
   Differentiable. This is the *only* term that breaks the permutation symmetry — by design, and now
   usefully (the action moves the believed-player).
3. **Recovery (no new module):** falls out of (1) — report the belief dynamics through crossings.

## Retrain
Retrain the predictor with belief-routed action (recipe weights + architecture unchanged). Now the action
is a *reliable* signal (routed in proportion to a belief that's right most of the time, vs the 56% hard
seed that made it noise), so the model can learn the player's action-response.

## The decisive gate — the model must actually USE agency (the real pass/fail)
Today: player error 1.83px under true-action AND NOOP (ignores the action). After retrain, **player-tank
prediction error under true-action must clearly beat NOOP** (and beat constant-velocity) — i.e. the action
carries predictive information the model uses. Report player error: true-action vs NOOP vs CV. **Without
this, "redundancy" is hollow** (you'd be routing an action the model ignores).

## Other gates
- **Honest routing-cost re-measure (on the agency-using model):** re-run swap-vs-oracle rollout gap. It
  should now be **nonzero but bounded-small + transient** (the earlier 0.000 was the agency-blind artifact);
  the soft belief should keep it small by routing correctly most of the time. Per-crossing distribution,
  not pooled.
- **Decorrelated separation / rollout gate (the "Combat works" milestone):** tank / opponent / shell
  separated; rollout error competitive. Decorrelated enemy first, tracking enemy second.
- **Recovery:** belief flattens at the crossing, re-sharpens after — report time-to-recover and that the
  player error in the ambiguous window is bounded + transient (human-MOT profile), per-crossing distribution.
- **No-regression (REQUIRED):** soft routing must **reduce to hard where the belief is confident**. On
  Pong/Breakout the effector is 100%-reliable ⇒ belief ≈ one-hot ⇒ routing unchanged ⇒ gates unchanged.
  Report effector-hit + the closed-game gates before/after; a strict generalization, nothing may move.

## Do NOT
- No appearance embeddings, no per-game/value cue, no hard identity commit — soft belief + belief-routing
  only. The mechanism is game-general (Space-Invaders-unchanged).
- Belief from **observed** action↔motion agency (the general agency mechanism), never from labels; ground
  truth eval-only for scoring.
- The agency-USE gate (true-action beats NOOP) is mandatory — do not declare success on swap-tolerance
  alone.
- Per-crossing distributions + decorrelated separation; not pooled means.
- Architecture FROZEN except the (re)trained predictor + the new soft-routing/belief; phase-1 regression if
  `models.py` is touched.

## Persist
`results/combat_redundancy.npz`: agency-use (player error true-action vs NOOP vs CV), routing-cost
swap-vs-oracle on the agency-using model (per crossing), belief-recovery time distribution, decorrelated
separation gaps (tank/opponent/shell) + rollout error, Pong/Breakout no-reg. Update
`SEED_ROBUSTNESS_REPORT.md`, `LEDGER.md` (soft-identity / belief-routing row + Space-Invaders-unchanged
test), `PHASE3_COMBAT_PLAN.md`, memory.

## Transferable result
An in-thesis **redundancy** mechanism — soft efference-copy identity (`P(slot=player)` from action↔motion)
+ belief-routed action + emergent post-crossing recovery — that (a) makes the world model **actually use
agency**, fixing the agency-blindness the hard seed caused; (b) **tolerates transient identity ambiguity**
with bounded, transient, recoverable cost (the human-MOT profile); (c) **binds Combat** as the N=3 result;
(d) generalizes to many-object / concurrent-phenomena scenes far better than per-object re-ID. No appearance
embeddings, no per-game cue. The honest off-ramp: if the retrained model can't be made to use the action
(true-action ≉ NOOP), that's a deeper action-conditioning problem in the predictor, named — not a
redundancy failure.
