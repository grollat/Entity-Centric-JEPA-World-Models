# Claude Code — GATE 7: learned multi-channel value (emergent threat/progress, no hand-labels)

**Why.** The perception-only controller barely fires. Root cause (code-confirmed): the AWR advantage is
**one-step** `A=V(s')−V(s)`, and a single scalar win-prob can't credit a **high-frequency parallel** action
like FIRE — firing's payoff (an alien cleared → higher win-prob) is realized only after the bullet's multi-frame
flight, so its one-step ΔV ≈ 0 and AWR never upweights it. (Contrast Combat, where firing is a discrete
*sequential* engagement a scalar value can credit.) A single value must encode all reward sources at once;
diffuse/parallel contributions wash out.

**The fix (grollat).** Replace the single scalar value with **N LEARNED value channels** that self-organize —
converging to ≈2 channels on SI (one tracking bombs/threat, one tracking aliens/progress) and to MORE on richer
games (PacMan: pellets, ghosts, power-pellet-mode, fruit) — with **zero game-specific code**. The policy
arbitrates over channels, giving the human behavior: keep firing-while-moving (progress channel), and when a
threat channel spikes, stop and dodge (it dominates the action). This is **HRA (which cracked Ms. Pac-Man) but
LEARNED not hand-specified**, structurally VDN/QMIX value-decomposition applied **over entities, not agents**.
It also **removes a scaffold**: the hand threat/target split (GATE 2) becomes emergent.

## GOVERNING RULES
- **Perception-only:** channels read the perceived entity-centric slots; the only game-specific input is the
  **reward** (Δscore, life-loss — permitted). No `g.info()`/hand entity-type labels on the path.
- **No hand-labels, fixed N:** do NOT pre-assign "threat"/"progress." Fix `N` (e.g. 4 — more than SI needs, so
  emergence is non-trivial and PacMan has headroom); let specialization emerge.
- **No hand constants / transferable:** channel count, horizons, routing sparsity derived/measured, asserted in
  the report; the same `N`-channel code must run all 5 games.

## THE CRUX — make channels SPECIALIZE (else they collapse to redundant copies)
- **Learned reward decomposition (the driver):** a small head splits each step's TRUE reward `r_t` into `N`
  non-negative components `c_1..c_N` with the hard constraint **Σ c_i = r_t** (reconstruct the real reward).
  Each channel `i` learns a value `V_i = E[Σ γ^k c_i]` (MC; TD collapses on perceived). Specialization emerges
  because the reward SOURCES are genuinely distinct (a life-loss event and a score event are uncorrelated → they
  fall into different channels).
- **Sparsity / entity-routing bias (what makes it interpretable):** penalize the decomposition so each reward
  event and each entity routes to FEW channels (L1/entropy on `c`, or a soft per-slot→channel assignment read
  from the entity latent). Without this the decomposition is non-unique and channels are arbitrary; with it they
  converge to entity-role channels.
- **Multi-horizon per channel:** give each channel a horizon tied to a MEASURED timescale (progress ≈ bullet
  flight; threat ≈ bomb fall) so the delayed fire→kill is creditable (ties to the value-equivalent
  direct-horizon idea).

## BUILD — cheapest-first, stop at first red

**GATE 7.0 — N learned channels SPECIALIZE on SI (interpretability first; no policy yet).**
Build the `N`-head value + learned reward-decomposition (Σc_i=r, sparse). Train on offline episodes.
*PASS iff:* (a) the decomposition **reconstructs** the true reward; (b) channels **specialize** — probe each:
on SI, ≈2 channels become active, one correlating with **life-loss & tracking bombs**, one with **score &
tracking aliens** — emergent, not told. Report channel→reward-source and channel→entity-type correlations.

> **⚠️ 7.0 is a LOW bar on SI (per the audit) — don't over-claim.** SI reward is two-valued (+1 kill / −8 hit)
> and the events are TEMPORALLY DISJOINT, so the scalar is never actually fused — k-means over it trivially
> finds the two centroids and routing-by-reward-value is tautological. That is clustering a bimodal scalar, NOT
> emergent disentanglement. The only non-trivial part on SI is the **value heads' entity correlations** (report
> them, but note they are modest). The real test of *learned decomposition* is a game where reward sources
> arrive **simultaneously fused** in one number — that is GATE 7.4 (PacMan: eat a pellet while closing on a
> ghost in the same step). Reserve the "emergent disentanglement" claim for 7.4.

**GATE 7.1 — the progress channel CREDITS FIRE (the firing-passivity fix; NO velocity needed).**
Re-derive the AWR advantage from the **per-channel** values (sum of channel advantages, or learned channel
weights), with the progress channel at the bullet-flight horizon.
*PASS iff:* fire% rises toward the geometric controller's, aliens actually get cleared, and the policy is no
longer offensively passive — **isolating and confirming the firing-credit hypothesis without touching velocity.**

> **⚠️ Risk flagged by the 7.0 audit — the horizon is load-bearing.** 7.0 showed the progress-channel *value*
> rises with #aliens-remaining (V·#aliens = +0.35), i.e. it learned a **long-horizon "remaining collectable
> score" value**. Against THAT value a successful shot *reduces* #aliens, so firing's advantage is only the
> discount of getting +1 sooner — near-zero, the same failure one level in. So 7.1 MUST evaluate the progress
> advantage at the **SHORT bullet-flight horizon**, where "FIRE → kill within the window" strictly beats "NOOP →
> no kill in the window." Report `A_progress(FIRE) − A_progress(NOOP)` at that horizon and confirm it's clearly
> positive BEFORE trusting the deployed fire%. If firing still doesn't rise, the horizon (not the decomposition)
> is the culprit.

**GATE 7.2 — the threat channel + velocity → dodging credited.**
The emergent threat channel needs a reliable approach signal → feed it the GATE-6 velocity/led-approach signal.
*PASS iff:* got-hit drops (the survival channel now sees descending bombs and credits dodging).

**GATE 7.3 — arbitration → the controller plays.**
Policy arbitrates the channels (fire-while-moving; threat channel dominates under danger).
*PASS iff:* win-rate rises off the random/dodge floor toward the geometric (100%) / oracle-attention (95%)
references — report the honest gap. (If 7.1 passes but 7.3 lags, the residual is the threat channel/velocity,
cleanly separated.)

**GATE 7.4 — GENERALITY of the credit mechanism (NOT a disentanglement proof — reframed after the SI audit).**
Run the SAME `N`-channel code on PacMan with zero game-specific change.
*PASS iff:* MORE channels populate by reward-source and play improves — demonstrating the credit-assignment
decomposition is general, not SI-fitted.

> **⚠️ Audit finding (2026-07-01) — do NOT claim "emergent disentanglement" here.** The SI router is
> **state-independent** (`μ_i` = scalar reward centroid; routing = pure reward-*value* clustering). That won SI
> trivially (bimodal scalar) and it **cannot disentangle genuinely fused sources** — and PacMan won't test that,
> because its rewards are ALSO sparse temporally-disjoint discrete events (pellet/power/ghost/death), just at
> more magnitudes. A value-router will populate more channels *by magnitude* = still multimodal-scalar
> clustering, useful for **credit** but not **disentanglement**. So: (a) 7.4 validly tests credit-assignment
> generality — keep it; (b) a real disentanglement claim needs reward sources that **co-occur and sum into one
> scalar** (continuous/shaped rewards) AND a **state/entity-conditioned router** with the sparse-but-balanced
> routing pressure — a separate, optional research track, not something the game ladder hands you. Don't dress
> magnitude-clustering as disentanglement in the paper.

## Persist
`phase4/` + `MULTICHANNEL_VALUE_REPORT.md`: the reward-reconstruction, the per-channel specialization probes
(channel→source/entity), the firing-credit before/after (fire%, aliens cleared), the dodging + arbitration
controller numbers vs references, and the PacMan generality result. Assert measured (not hand-set) N/horizons/
routing. Update memory + paper. **Headline if it lands:** a learned multi-channel value that self-organizes into
emergent threat/progress channels (no hand-labels), crediting the parallel action a scalar win-prob washed out —
turning the passive controller into a player, on a general decomposition that enriches on harder games.
