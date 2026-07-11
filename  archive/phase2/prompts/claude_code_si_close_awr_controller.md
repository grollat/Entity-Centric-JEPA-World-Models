# Claude Code — Lean close of SI: GATE 4 (AWR policy, action-from-V) + GATE 5 (grep-clean bench)

**Goal:** remove the LAST hand-coded scaffolds from the SI controller — the analytic leading intercept and the
hand-coded dodge/fire logic — and replace them with a **learned policy whose action is inferred from the value
model**, perception-only. Outcome = a fully-learned, perception-only SI player. This **closes SI as a Section-1
deliverable.**

**Framing (read first — this is a consolidation step, not a thesis advance).** We established that SI's
determinism (lockstep formation → position encodes velocity) makes the forward-dynamics agenda
(value-equivalent rollout, predictive ε, precision-wall) **unvalidatable on SI** — those move to Combat. GATE 4
is exempt from that blocker because it is **policy-learning + scaffold-removal, not forward prediction**, so it
*is* testable on SI. Therefore:
- **DO build:** the AWR policy (action from V) + grep-clean bench, on the attention stack **as it currently is**.
- **DO NOT touch:** predictive-ε, the reconciled priority loop, recruitment-as-persistent-slot, or the
  value-equivalent rollout. Accept the audited attention caveats (selection-neutral priority, proxy
  recruitment, masked ε) for this SI controller. Those are forward-dynamics-dependent and belong on Combat —
  do not reopen them here.

## GOVERNING RULE — perception-only (unchanged)
The policy + attention path may read ONLY perception outputs: bound **slots** (ship + the foveated
target/threat from the counterfactual-reward attention), the **field/gist**, the orientation head. **Forbidden:**
`g.info()`/true positions, sim-config (`base_speed`/`speedup`/`dir`/`bomb_speed`), `shoot_target`/`dodge_target`,
the **analytic leading intercept** (`tx + base_speed·… ·flight`), analytic time-to-impact. **Permitted
game-specific:** the sim, the action set, the reward.

## THE TRAP (the Phase-3 lesson — do not regress)
"Action = argmax-V over a rollout" is the **pessimistic vmpc that froze and lost 0**. The policy MUST be
**optimistic / act-biased**: advantage-weighted regression, $\pi(a|s)\propto\exp(A(s,a)/\beta)$, with
commitment and **NO laziness/deadband term**. Validate that it ACTS, not just that it scores.

## What exists to build on
- `phase4/si_control.py` — the hand-coded optimistic controller (`optimistic_action`): the reference behaviour
  to MATCH (win-rate, fire%, move%) and the thing whose hand logic the policy replaces.
- `phase4/si_attn_bench.py` — `learned_action` contains the **analytic leading** + hand dodge: the SCAFFOLD to
  delete.
- `phase4/si_cf_perceived.py` — the perception-only **counterfactual-reward attention** (foveated target/threat
  from perceived slots, variant-B perceived seed). Use its output AS-IS as the policy's attended-slot input.
- `phase4/si_perceived_value.py` — perceived value $V$ (AUC 0.91): the **critic** (MC; TD collapses on
  perceived — keep MC).
- `phase4/si_world.py` — world model, only if you need a one-step $s'$ for the advantage estimate.

## GATE 4 — implement (AWR policy, action inferred from V)
- **State (perception-only):** $s = $ [perceived ship slot, foveated TARGET slot, foveated THREAT slot, field
  gist]. The foveated target/threat come from the counterfactual-reward attention (perceived) — NOT `g.info()`.
- **Critic:** the perceived MC $V(s)$ (reuse / retrain on the same perceived state).
- **Advantage:** $A(s,a) = Q(s,a) - V(s)$ with $Q$ from a one-step lookahead ($V$ of the predicted next state)
  or from MC returns with the $V$ baseline. Stop-grad the value used as the AWR weight.
- **Policy:** $\pi(a|s)$ trained by advantage-weighted regression, weights $\propto\exp(A/\beta)$, act-biased,
  commitment, no deadband. Action set = SI's (NOOP/FIRE/LEFT/RIGHT).
- Train on offline episodes under varied behaviour policies (optimistic / random / dodge-only) — the value
  INPUT and the policy INPUT must be perceived; the data-gen behaviour policy may be anything.

## Validation — PASS iff all hold
- **(a) It ACTS (not the vmpc freeze):** fire% and move% comparable to `optimistic_action` — explicitly check
  it is not frozen/passive.
- **(b) Leading is EMERGENT (the key scaffold-removal proof):** with NO analytic intercept anywhere, the policy
  still aims AHEAD of the laterally-moving target (it leads). Demonstrate by ablation — confirm no kinematic
  helper is on the path and it still leads — and by measuring shots that connect on moving aliens.
- **(c) It PLAYS:** win-rate above the dodge/random floor (dodge ~2–7%, random ~25%), reported honestly against
  the geometric (100%) and oracle-attention (95%) references — the gap is the cost of full learning.

## GATE 5 — grep-clean bench (fold in here to close SI)
- **(a) grep-clean:** no `g.info()`, sim-config, `shoot_target`/`dodge_target`, analytic intercept/TTI in the
  deployed policy + attention path. (The known GATE-2 debt — `cf.candidates` oracle enumeration, `w._slots`
  oracle tracked-set — must be off the **deployed** path or replaced by the proposer detections.)
- **(b) perceived, not oracle:** every input traces to perception; the foveated positions **jitter** (perfect
  tracking is the oracle tell).
- **(c) benched** vs geometric (100%) and oracle-attention (95%) — report the gap.

## Persist
`phase4/` + report: the AWR policy, the acts/leads-emergent/plays evidence, the grep-clean proof, the
end-to-end win-rate vs the two references. Update `LEDGER.md`/memory. **Headline if it lands:** a fully-learned,
perception-only SI controller — analytic leading and hand dodge removed, action inferred from V, plays above
floor, grep-clean — **SI closed for Section 1.** Note honestly: this is scaffold-removal/consolidation; the
forward-dynamics claims (value-equivalence, predictive ε, precision) are deferred to Combat, which is their
proper venue.
