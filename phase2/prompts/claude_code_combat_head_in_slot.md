# Claude Code — Combat build-9: head owns the slot's orientation (write-back + feed-forward), oracle-gated

## Why
Build-8: orientation must live in the slot (downstream dynamics use heading) but its *prediction* can't
come from the relational predictor (differencing the noisy slot→o readout is low-SNR). The head predicts it
cleanly. So: **the head owns the slot's orientation channel; the relational predictor owns the rest.** Feed
the head's result into the slot rather than letting the predictor predict it. Two injection points:
- **Write-back** (after the predictor): keeps rolled-out orientation accurate — fixes build-8's rollout
  degradation. Safe/expected.
- **Feed-forward** (head's $o_{t+1}$ injected *before* the predictor's next step): the predictor then sees
  the **correct heading** when predicting the next position. Combat position is heading-coupled (the tank
  translates along its heading), so a clean heading could improve **position** rollout — the capstone's
  other residual (scene rollout 60–78px). This is a real shot at the scene-prediction ceiling, but the
  position gain is a **hypothesis** (the predictor has to actually use heading).

## Stage 0 — ORACLE-heading precheck (cheap, decisive; gates the feed-forward build)
Before building any head-integration, test the hypothesis cleanly: inject the **true sim heading**
(eval-only) into the slot's orientation channel at each rollout step (overwrite), roll position forward,
and ask: **does position rollout error improve vs build-6 / CV?**
- This isolates "does the predictor use heading for position" from "is the injection clean" — avoiding the
  ambiguous null that inject/subtract would give.
- **Decision:** oracle heading improves position ⇒ heading-coupling is real ⇒ build Stage 2 (the prize
  exists, and Stage-0 is its ceiling). No improvement ⇒ the predictor doesn't use heading for position ⇒
  **skip the feed-forward**, ship only Stage 1, save the build.

## Stage 1 — orientation write-back (do regardless — the explicit-pose integration)
Carry orientation as an **explicit state** (the existing second-order/explicit-velocity pattern, applied to
pose): $o_{\text{seed}}=$ pixel-read; each step $o \leftarrow o + \mathrm{head}([o,a])$; after the predictor
produces $\hat\vz_{t+1}$, **overwrite its orientation channel** with $o$. Fixes build-8's rollout
degradation (orientation no longer round-trips through the noisy slot→o readout).
- **The overwrite (the wrinkle — orientation is entangled additively via `ori_mlp` in the 32-d slot):**
  inject/subtract $\hat\vz \leftarrow \hat\vz - \mathrm{ori\_mlp}(o_{\text{decode}}(\hat\vz)) + \mathrm{ori\_mlp}(o)$
  as the cheap version (uses the noisy decode only to *remove* the predictor's junk orientation, then adds
  the head's clean one). It is a **stopgap** — it re-touches the noisy decode build-8 told us to stop
  using — so if Stage 2 confirms the prize, move to a **dedicated orientation sub-channel** (a reserved
  slot slice only the head writes, masked from the predictor's orientation output; cleaner, needs a retrain).
- Report **orientation rollout error vs horizon** (the drift curve) — should stay accurate vs build-8.

## Stage 2 — head-integrated feed-forward (ONLY if Stage-0 oracle helps position)
Inject the head-integrated $o$ into the slot **before** the predictor's next step, so it predicts position
with the clean heading. Headline test: **does it improve POSITION rollout vs build-6/CV, toward the Stage-0
oracle ceiling?** inject/subtract first; dedicated sub-channel if the gain is real and worth the clean
build.

## Train-time (REQUIRED — else off-distribution at rollout)
Train the head on its **integrated** $o$ input (scheduled-sampling: feed the head its own running $o$, not
only the pixel-read), so it's robust to the rollout regime where $o$ drifts from pixel-o. A head trained
only on pixel-o will look great 1-step and degrade in rollout for the wrong reason.

## Do NOT
- Oracle heading is Stage-0 **eval-only** (the hypothesis test) — never deployed.
- Do NOT build Stage 2 unless Stage 0 confirms heading helps position.
- Train the head on integrated $o$, not just pixel-o.
- Inject/subtract is the stopgap; the dedicated sub-channel is the clean home if the prize holds.
- Flag-gated, default-off; phase-1 bit-identical regression must still pass; closed games (ori$=\varnothing$)
  unaffected.

## Persist
`results/combat_headslot.npz`: Stage-0 oracle-heading position rollout vs build-6/CV (ceiling + go/no-go);
Stage-1 orientation rollout error vs horizon (write-back drift); Stage-2 (if run) head-integrated position
rollout vs CV vs the Stage-0 oracle ceiling; phase-1 no-reg. Update `SEED_ROBUSTNESS_REPORT.md`,
`LEDGER.md`, `PHASE3_COMBAT_PLAN.md`, memory.

## Transferable result
The head **owns** the slot's orientation (explicit-pose integration + write-back) → orientation stays
accurate through rollout, fixing build-8's degradation, with the clean division "head owns pose, relational
predictor consumes it." And IF heading-coupling is real (the oracle precheck decides), the head-integrated
**feed-forward** gives the predictor a clean heading and improves **position** rollout — a principled attack
on the scene-prediction ceiling, not just orientation. Or a clean negative: the predictor doesn't use
heading for position, banked from the oracle precheck before any machinery is built.
