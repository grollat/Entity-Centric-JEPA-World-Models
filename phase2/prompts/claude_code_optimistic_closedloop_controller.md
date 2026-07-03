# Claude Code — Combat controller: optimistic, closed-loop, act-biased (precision is NOT the wall)

## The reframe (why this, and why it overturns "rollout precision is the deployable wall")
The 2×2 said the deployable controller (vmpc) is rollout-limited. That conclusion was **conditional on an
open-loop, pessimistic controller** — and the controller, not the precision, is the real wall. Evidence
already in the table: **oracle_rollout, with a *perfect* transition, is still passive and caps at 5/10** —
if precision were the wall, a perfect crystal ball would convert, and it doesn't. The decision rule
(greedy-argmax over V of a rolled-out future) is *pessimistic*: it only fires if the rollout confirms a clean
hit, and an imprecise rollout almost never does → the model sits and draws.

Humans don't plan a precise open-loop shot. We act under an **optimistic, goal-directed prior** (imagine the
target hit, fire because we're *roughly* aligned), observe the real outcome, and **self-correct on the next
iteration**. The precision lives in the **feedback loop**, not the forward model — closed-loop control
substitutes for open-loop precision. This task builds that controller and tests, decisively and cheaply,
whether a great action selector beats a precise rollout.

## Design principles
- **Optimistic, goal-conditioned action selection.** Act *toward* the objective (fire when roughly aligned;
  turn to reduce aim error), do NOT require the rollout to confirm a precise hit. Evaluate optimistically
  (act under the prior that you'll succeed), not pessimistically (wait for certainty).
- **Fast closed-loop iteration.** Re-decide every frame from the freshly *observed* state; short horizon
  (1–3 steps) for a *rough* lookahead only (am I roughly going to be aligned? is a shell roughly incoming?).
  Correction comes from observation, not from a precise forward simulation.
- **Act-biased / anti-passivity dominant.** A low, permissive threshold to fire/act when roughly aligned —
  the failure is over-passivity, so bias toward decisive action.
- **Keep commitment, DROP laziness.** Hysteresis to not dither mid-maneuver is fine; the deadband/energy
  laziness term is *wrong here* — it amplifies the exact passivity we're fixing. Do not add it.

---

## STAGE 1 — The decisive swap (cheap; same imprecise world model)
Keep the **imprecise world-model rollout** (the vmpc setting — do NOT improve precision, do NOT use the true
sim). Change **only the decision rule** to optimistic-closed-loop:
- **Fire** when alignment (player heading vs.\ bearing-to-enemy — both now in the state) is within a
  *permissive* tolerance $\tau$ and the line is roughly clear — NOT when the rollout predicts a precise hit.
- **Aim** by turning to reduce the *observed* aim error each frame (closed-loop), not by planning a precise
  open-loop turn sequence.
- **Dodge** when a short, rough lookahead says a shell is roughly on a collision course (optimistic/rough,
  not a precise intercept prediction).
- **Re-decide every frame** from the observed state; horizon 1–3 for the rough estimate.

**Gate 1 (the decisive test of the claim):** does this controller **convert (win) with the *same* imprecise
world model** that gave vmpc 0/8? Re-run the exact 2×2 columns plus this controller. **If the
optimistic-closed-loop controller on the imprecise world model wins well above vmpc (0) and toward
oracle_both (10)** — precision was never the deployable wall, the controller was. Report wins / fires% /
got-hit, and sweep $\tau$ (the act-bias) to show the passive→decisive transition.

---

## STAGE 2 — Make it learned and general (only if Stage 1 confirms)
Replace the hand-rules with a **learned optimistic act-policy** $\pi(a\mid s)$ that keeps the philosophy:
trained to act toward the goal under an optimistic prior (e.g.\ goal-conditioned / advantage with an
*optimistic* aggregate over rollout samples — max or success-conditioned, not the pessimistic mean), with the
act-bias and commitment (no laziness) baked in, re-evaluated closed-loop each frame. Use V as the
objective/critic. Then amortize into the MLP (distill or advantage-weighted regression) as before.
**Gate 2:** the learned closed-loop controller on the world-model transition wins, closing the deployable gap
the open-loop MPC could not — the genuine "the model plays" result.

---

## The honest floor (so we don't over-rotate)
Iteration beats precision only when (i) the controller can **sense** the error to correct — heading is now in
the state, so it can; (ii) the loop is **fast** (re-decide each frame); and (iii) each shot's success isn't
pure chance — so *some* rough precision must exist. The claim is not "precision is irrelevant," it is
"**rough** precision + fast self-correction beats a precise open-loop rollout." Report the per-shot hit rate
to confirm it's above chance (the floor is met).

## Do NOT
- Do NOT improve rollout precision or use the true sim in Stage 1 — the whole point is to win *despite* the
  imprecise model. (If Stage 1 fails even with permissive $\tau$, *then* precision/sensing is implicated.)
- Do NOT require the rollout to confirm a precise hit before firing (the pessimism that causes passivity).
- Do NOT add a deadband/energy-laziness term — it amplifies the passivity. Keep commitment/hysteresis only.
- Do NOT plan a long open-loop trajectory — short horizon, re-decide every frame from observation.

## Anchors & persist
Anchors: oracle_both = 10 (ceiling), vmpc = 0 (the open-loop baseline this replaces), random = 2 (floor).
Update `phase3/WINPROB_VALUE_MODEL_REPORT.md` (the new controller column in the 2×2, the $\tau$ sweep, per-shot
hit rate) and memory. If Stage 1 wins on the imprecise model, bank the headline: **a fast, optimistic,
self-correcting action selector outperforms a precise open-loop rollout — closed-loop feedback substitutes
for forward-model precision** — and the deployable "the model plays" result is in hand for the paper's Part III
without closing the precision limit at all.
