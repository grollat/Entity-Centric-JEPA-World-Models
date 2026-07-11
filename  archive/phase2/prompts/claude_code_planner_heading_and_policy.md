# Claude Code — Combat controller: heading-in-value fix + an action-economy policy

## Where this comes from (the localized bottleneck)
The 2×2 oracle ablation (`phase3/WINPROB_VALUE_MODEL_REPORT.md`) settled why the V-MPC controller plays
badly (1/7/4, barely above random): **not** rollout precision (oracle_rollout = true sim + learned V still
won only 3) and **not** off-policy calibration. The decisive cell is **oracle_rollout (3) vs oracle_both
(10)** — same true transition, only the value differs — so with the rollout held perfect, **the value V is
the bottleneck**, and specifically: V is **heading-blind** (the VC 4-slot latent carries positions, not
orientation; VC-latent heading R²≈0). V cannot see whether the tank is aimed at the enemy — the entire point
of combat — so the controller fires wildly or sits passively. (It also explains AUC 0.78: under the aim
policy the player is always auto-aimed, so V never had to learn aiming.)

This task does two things in order: **(Stage 1)** fix the value state so V can see aiming, and **(Stage 2–3)**
fix action selection with an advantage-gated, multi-step, minimum-effort policy — first as a shaped MPC cost
(cheap, no new network), then amortized into an MLP.

---

## STAGE 1 — Heading-in-value fix (the prerequisite; ~15-min retrain + re-bench)
**Add disambiguated heading to the value state.** Append the M2 pose channel's **full, direction-
disambiguated heading $[\cos\theta,\sin\theta]$** (0–2π) for **player and enemy** to V's input state.
- **Use the FULL direction, NOT the mod-π pose tensor.** M2's native output is $[\cos2\theta,\sin2\theta]$
  (axis, mod π) — under which facing *toward* vs *away* from the enemy are identical, so it would leave V
  blind to aiming in a subtler way. M2 already resolves the 180° ambiguity with the third-moment skew; feed
  V the disambiguated $[\cos\theta,\sin\theta]$.
- **Raw heading, NOT a hand-engineered aim feature.** Give V the raw per-entity headings and let it learn the
  alignment itself (it already has both positions). Do NOT inject a Combat-specific `dot(heading,
  bearing-to-enemy)` scalar — that is a game-specific scaffold the project removes. Fallback only if raw
  underperforms (see gate): add the alignment feature, and label it as a measured concession.
- Retrain V with the existing recipe (MC then TD(0)/n-step, **stop-grad bootstrap target mandatory**,
  clock-robust with [score,time] context where used).

**Gate 1 (the confirmation):** re-run the **exact same 2×2 ablation** (oracle_both, oracle_rollout, oracle_v,
vmpc + aim/random refs). **oracle_rollout must jump from 3 toward oracle_both's 10.** If it does, heading-in-
state is confirmed as the fix and we proceed. If it does not jump, the missing piece is richer than heading
— stop and re-diagnose (do not proceed to Stage 2). Also report the new Gate-1 AUC and whether V now
discriminates aimed vs un-aimed states.

---

## STAGE 2 — Shaped MPC: an action-economy controller (cheap-first, NO new network)
With a heading-aware V, fix the *myopic, passive* action selection by shaping the **existing MPC cost**
(`phase2/portability/combat_planner.py`) — no learned policy yet, so this tests the action-economy hypothesis
for almost free. Add four advantage-gated terms (everything keyed on the advantage
$A(s,a)=V(\mathrm{roll}_k(s,a))-V(s)$, computed over a **k-step** rollout):
- **Multi-step horizon (the real lever).** Score k-step action *sequences*, not 1-step greedy — a 1-step V
  cannot value lining up (turning raises V only when the shot lands later). This is what lets
  "turn now → fire in 3" score, fixing the "never sets up" failure.
- **Advantage-gated deadband laziness.** Act only when the best action beats coasting by a margin:
  $\max_a A(s,a) - A(s,\textsc{noop}) > \tau$. When the trajectory is already improving ($A(\textsc{noop})>0$),
  NOOP wins by construction — the "do nothing if the game evolves toward a better outcome" term.
- **Commitment / hysteresis.** A switching cost on $a_t\neq a_{t-1}$, waived only when $\Delta A$ justifies
  it — kills dithering, commits to a maneuver.
- **Anti-passivity + control effort.** The deadband margin is *finite*, so a high-advantage action overrides
  (don't freeze); a small LQR-style control-effort penalty on non-NOOP actions makes minimal action the
  default. These two together = "decisive when it matters, lazy when it doesn't."

**Gate 2:** the shaped, heading-aware MPC starts **lining up and firing** — fires% and win-rate climb toward
oracle_both; passivity (draws) and wild-fire (got-hit) drop. Report the same table columns.
**Ceiling check (one run):** also run the shaped MPC with the **true sim rollout** (oracle-rollout) — this is
the achievable ceiling and tells you how much the world-model rollout's imprecision still costs once the
value and the policy are fixed.

---

## STAGE 3 — Amortize into an MLP policy (then self-play)
Once the shaped MPC plays well, distill it into a fast reactive **policy MLP** $\pi(a\mid s, V, a_{t-1})$:
- Input: the (heading-aware) slot-state, the win-prob $V(s)$, and the previous action (for hysteresis).
- Output: the next action — and, ideally, a **short action sequence / predicted multi-step win-prob
  trajectory** (so the multi-step structure is in the network, not just the planner).
- Train by either **(a) distillation** of the shaped MPC's chosen action, or **(b) advantage-weighted
  regression** with V as the critic ($\pi$ pulled toward high-advantage actions, weighted by $\exp(A/\beta)$).
  Bake the **energy/laziness, commitment/hysteresis, and anti-passivity** terms in as auxiliary losses so the
  MLP inherits the action economy, not just the argmax.
- **Then self-play to sharpen** (on-policy, stop-grad invariant kept) — but only *after* Stage 1 made the
  state sufficient: self-play on a heading-blind state could never have valued aiming, which is why it was
  the wrong first move.

**Gate 3:** the MLP matches the shaped MPC's win-rate at a fraction of the compute (amortized planning), and
self-play closes the remaining gap to oracle_both.

---

## Do NOT
- Do NOT feed V the mod-π pose tensor (use disambiguated full heading) or a hand-engineered aim-dot-product
  (use raw heading; alignment feature is a labelled fallback only).
- Do NOT proceed to Stage 2 if Gate 1's oracle_rollout doesn't jump — re-diagnose instead.
- Do NOT build the MLP (Stage 3) before the shaped MPC (Stage 2) plays well — shape the cost first; the MLP
  amortizes a working planner, it doesn't rescue a broken one.
- Do NOT start self-play before the heading fix — a perfectly on-policy V on a heading-blind state still
  can't value aiming.
- Keep the stop-grad bootstrap target (the mandatory anti-collapse invariant) throughout.

## Persist
Update `phase3/WINPROB_VALUE_MODEL_REPORT.md` (the re-run 2×2 with heading; the shaped-MPC table; the
ceiling-check) and memory. Report per stage: the 2×2 table, fires%/got-hit/win-rate, and the achievable
ceiling. If Gates 1–2 pass, Combat is genuinely *playable* by the model — the Part III "the model plays"
result the three-part paper is waiting on.
