# GATE 7 — learned multi-channel value (emergent threat/progress, no hand-labels)

**Why.** The perception-only controller (GATE 4) barely fires. Code-confirmed root cause (grollat): the AWR advantage
is one-step `A=V(s′)−V(s)`, and a single scalar win-prob can't credit FIRE — firing's payoff (alien cleared → higher
win-prob) lands only after the bullet's multi-frame flight, so its one-step ΔV≈0 and AWR never upweights it. Fix:
replace the scalar value with **N learned value channels** that self-organize (HRA, but LEARNED) — on SI ≈2 roles
(progress/aliens, threat/bombs). `phase4/si_multichannel.py`.

## Method (perception-only, no hand entity-labels)
- **State:** the perceived wide slots (`policy_state_wide`). **Reward:** `+1` per `alien_destroyed`, `−8` per
  `player_hit` (Δscore / life — permitted) — the two terms are **fused into one scalar before the model sees it**;
  the decomposition is never handed the source split.
- **Mixture of reward-experts:** per-channel scalar reward centroid `μ_i` (a 1-D reward mixture — state-INDEPENDENT
  routing, so it can't collapse to a shared `E[R|s]`), init by **k-means++ over observed reward events** (random
  data samples, not hand values), sharp responsibilities `ρ_i=softmax(−(r−μ_i)²/τ)`, `c_i=ρ_i·r` (Σc_i=r exact).
  Value head `V_i(state)` = MC return of `c_i`.
- **Audit (grollat's check):** the LOSS consumes only the perceived state + the scalar reward. No true positions,
  no entity-type labels, no `g.info()`. Bomb-proximity / #aliens / kill-hit flags are **eval-only** interpretation.
  Symmetry break is data-random k-means++, so *which* channel claims which source is discovered, not planted.

## ⚠️ 7.0 is a LOW bar on SI — don't over-claim (grollat audit)
SI reward is two-valued (+1 kill / −8 hit) and the events are **temporally disjoint**, so the scalar is never
actually *fused* — k-means over it trivially finds the two centroids and routing-by-reward-value is near-tautological.
That is clustering a bimodal scalar, **NOT emergent disentanglement**. The only non-trivial part on SI is the **value
heads' entity correlations** (below — and they are modest). The real test of *learned decomposition* is a game where
reward sources arrive **simultaneously fused** in one number → reserved for **GATE 7.4 (PacMan)**.

## GATE 7.0 — channels SPECIALIZE (PASS, but see the low-bar caveat above)
Trained on 70 offline episodes (77350 states, 1458 kills, 95 hits), N=4.
- **(a) reconstruction** Σc_i = r exact (0.0).
- **learned centroids** `μ = [+1, −7.98, −7.9, +1]` — discovered both reward clusters from the scalar reward.
- **(b) specialization (emergent):**

| channel | ρ on KILLs | ρ on HITs | role | V·bombdist | V·#aliens |
|---|---|---|---|---|---|
| 0, 3 | 0.50 | 0.00 | **PROGRESS** (aliens/score) | −0.21 | **+0.35** |
| 1, 2 | 0.00 | 0.50 | **THREAT** (bombs/life) | **+0.10** | −0.03 |

The channel **values** key on different entities — threat-value rises when bombs are far (+0.10) and ignores aliens
(−0.03); progress-value tracks aliens-remaining (+0.35) — emergent from the perceived latent, not in the loss.
- **Honest caveat:** N=4 resolved into 2 *roles* carried by duplicate channels (routed share 0.33/0.17/0.16/0.33),
  not 2-active-2-dormant. A usage-sparsity/L1 term would prune to 2; the policy sums per-role so this is cosmetic.

## GATE 7.1 — the progress channel credits FIRE (PASS; and it subsumes 7.2/7.3 on SI)
Advantage `A = Σ_i [G_i^{Hi}(realized) − V_i(s_t)]` with per-channel **horizon-truncated** values (no long-horizon
bootstrap): progress channels (μ>0) at the **measured** fire→kill horizon **Hp=16**, threat channels (μ<0) at Ht=5.

**Mandated FIRE−NOOP diagnostic** (grollat) over 2159 fire-eligible states: `ΔG(FIRE−NOOP)@Hp=16 = +0.082`
(truncated, no bootstrap) — >0, FIRE is credited at the horizon. **Honest correction:** the predicted cancellation
did **not** occur — the bootstrapped `ΔA = +0.115` is also positive (not ≈0). On SI the remaining-score cancellation
is **mild** (most eligible fires miss → `V_progress` barely drops); the **load-bearing lever is the HORIZON**
(one-step H=1 credit ≈0 → the GATE-4 failure; fire-kill horizon H=16 credit >0). The truncated design is cleaner and
kept, but was not strictly necessary here.

**Deployed (perception-only, 3 seeds, held-out episodes):**

| seed | fire% | aliens-cleared | WON | got-hit |
|---|---|---|---|---|
| 0 | 56% | 22.6/24 | 62% | 28% |
| 1 | 53% | 22.8/24 | 80% | 20% |
| 2 | 68% | 23.0/24 | 70% | 8% |
| **mean** | **~59%** | **22.8/24** | **~71%** | **~19%** |

vs GATE-4 AWR (fire 14%, ~0 cleared, 0% won, got-hit 92%), random (35% won), BC-balanced (67% won),
oracle-attention (95%), geometric (100%). **The multi-channel value turns the passive controller into a player.**
Notably it also fixed **dodging** (got-hit 92%→~19%) with no explicit velocity work: the **threat** channel's
short-horizon advantage credits moving away from imminent hits — so 7.2/7.3 largely fell out of the decomposition.
This re-confirms the earlier "perceived velocity is the wall" conclusion was wrong; the wall was value-credit.

**Honest caveats:** (i) still short of geometric 100% — the ~29pt gap is the cost of full learning; (ii) Ht=Hp//3 is
a hand ratio, not yet measured (should be the bomb-approach time) — a documented refinement, result robust to it;
(iii) 7.0's specialization on SI is a low bar (see above) — the disentanglement claim is still owed by 7.4 (PacMan).

## Next
- **GATE 7.4** — PacMan generality: same N-channel code, do MORE channels populate (pellets/ghosts/mode/fruit) with
  *fused* simultaneous rewards — the real emergent-disentanglement test.
- Optional polish: measure Ht (bomb-approach); usage-sparsity to prune N=4→2 active; close the gap to geometric.
