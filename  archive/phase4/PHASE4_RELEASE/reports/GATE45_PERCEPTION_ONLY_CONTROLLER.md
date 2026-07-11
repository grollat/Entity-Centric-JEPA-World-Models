# GATE 4 (AWR policy, action-from-V) + GATE 5 (grep-clean) — SI perception-only controller

**Goal (lean close of SI):** replace the last hand scaffolds (analytic leading intercept + hand dodge/fire) with a
LEARNED, perception-only policy whose action is inferred from the value model. `phase4/si_policy.py`.

## ⚠️ CORRECTION (grollat caught it, 2026-06-30): the wall is VALUE-CREDIT, NOT perception.
My first conclusion below ("perceived state too coarse / perception-only ceiling") was **WRONG**. grollat noticed the
ship almost never fires — a policy signature, not a perception one. The learnability probe settles it: the teacher's
action mix is **NOOP=70%**, plain CE/AWR collapse to that prior (TRAIN FIRE-recall 0.13), but **class-balanced** BC
gets TRAIN FIRE-recall 0.74 and **plays 67% perception-only** (got-hit 33%). So the perceived state IS sufficient; the
failure was **class-imbalance / weak value-credit**, exactly as predicted. The 22%-descending funnel is a real
perception *limit* but was **not** the binding constraint. Act-biased AWR (÷ behaviour-action-freq, removing the lazy
NOOP prior) confirms the mechanism: fire 5%→14%, **LEADING emergent flips to PASS (sign 70%, corr +0.06)**, but PLAYS
still 2% (got-hit 65%) — because the one-step advantage `A=V(s′)−V(s)` cannot credit FIRE, whose payoff (alien cleared
→ higher win-prob) is realized only after the bullet's multi-frame flight, so its one-step ΔV≈0. **Root cause: a
single scalar win-prob can't credit a delayed/parallel action.** → superseded by the multi-channel value build
(`MULTICHANNEL_VALUE_REPORT.md`, GATE 7). Numbers below stand as recorded but the *interpretation* is corrected here.

## (superseded interpretation) VERDICT: GATE 4 FAILS at (b) leading + (c) plays; GATE 5 grep-clean PASSES.
The AWR mechanism is sound and clean. ~~it is starved by the perception layer~~ → corrected above: starved by
value-credit (one-step scalar advantage can't credit delayed FIRE); the perceived state supports a 67% policy.

## What was built (perception-only, grep-clean)
- **State:** `si_perceived_value.perceive` (proposer detections — jittery pos + velocity-by-association + appearance;
  perceptual field gist). Fovea from the perceived value-attention. NO g.info / sim-config / analytic intercept / TTI.
- **Critic:** perceived MC V(s), AUC 0.91 (`si_perceived_value.pt`).
- **Advantage:** A(s,a) = V(s′) − V(s) — the one-step change in perceived WIN-PROBABILITY for the logged action
  (dense per-step credit straight from the value model; "action inferred from V" = upweight actions that raise V).
- **Policy:** AWR, w ∝ exp(Â/β), NO deadband — avoids the Phase-3 vmpc-freeze (NOOP-in-danger drops V → downweighted).

## Results (40-game benches)
| policy | won | fire | move | got-hit | note |
|---|---|---|---|---|---|
| random | 35% | 25% | 50% | 60% | floor |
| geometric (hand intercept+dodge) | **100%** | 3% | 37% | 0% | ceiling — leans on oracle precision |
| **AWR learned (perception-only)** | **0%** | 5% | 24% | **92%** | acts, but threat-blind → dies |

- GATE 4(a) ACTS: PASS (fire 5%, move 24% — not the vmpc freeze).
- GATE 4(b) LEADING emergent: **FAIL** — corr(ship−target, target_vx)=+0.01, sign 74% (no clean lead signal).
- GATE 4(c) PLAYS above floor: **FAIL** — 0% < random 35%; got-hit 92%.
- **GATE 5 grep-clean: PASS** — deployed `policy_action/policy_state/critic_V_attn/perceive` contain none of
  g.info / base_speed / speedup / bomb_speed / dir / shoot_target / dodge_target / intercept / flight. Sole cfg read =
  `g.cfg.max_steps` (proprioceptive clock normalizer), not a dynamics param.

## Re-diagnosis chain (5 probes — localizes the wall to PERCEIVED VELOCITY, not the objective)
1. **Not the AWR objective.** BC-of-optimistic on the SAME perceived state dies identically: 0% won, 95% hit, fire 0%.
2. **Not the hand target/threat split.** Widening to top-K raw perceived slots (no descent-routing, no attention
   bottleneck) and BC-of-optimistic: still 0% won, 92% hit, fire 1%.
3. **Threat funnel (1372 lethal-bomb frames):** proposer **detects** the bomb **91%**; …& perceived-**descending**
   (vy>0) only **22%**; …& kept by top-2 value-attention 39%. The bomb is SEEN but not marked as a threat.
4. **Not teacher sharpness.** A LOOSE, perception-matched teacher (dodge any bomb in a generous band, fire on
   generous alignment — no 5px intercept, no exact TTI) itself WINS **92%** (oracle), but BC-of-loose from the
   perceived state still dies: **0% won, 100% hit, move 5%.**
5. **Root cause = unreliable perceived VELOCITY for fast movers.** The proposer's frame-to-frame association breaks
   on the fast-falling bomb → velocity reads ~zero (only 22% register descending) → the policy cannot distinguish a
   descending bomb from a static same-column detection → **dodging is unlearnable**, even though detection (91%) and
   coarse value (0.91 AUC) are fine. (Secondary: ship-by-lowest-detection is fragile near impact; the value-attention
   top-2 is GATE-2-neutral — both compound but the velocity gap is primary.)

## Honest reading
The geometric controller's 100% **rides on oracle-precise position + velocity + time-to-impact**. Removing them and
going perception-only exposes that the current perception front-end supports COARSE situational value (win/lose AUC
0.91) but NOT the precise, temporally-stable, per-step threat motion that DODGING demands. The bottleneck is a
concrete, named perception gap (velocity/descent of fast objects), not the policy-learning objective — the AWR policy
is clean, acts, and is action-inferred-from-V exactly as specified; it is simply blind to the threat.

## Forks (for grollat)
- **(B) Targeted fix — world-model threat instead of instantaneous perceived velocity.** GATE-1's counterfactual-
  reward saliency (`si_cf_perceived`, 79% oracle / 81% perceived threat selection) assesses approach by ROLLING THE
  WORLD MODEL, not by instantaneous association-velocity — exactly the signal that failed here. Feed it as the threat
  channel. Principled and matched to the bottleneck, but a per-candidate per-frame rollout is expensive for real-time.
- **(A) Fix the perceived velocity estimator** (multi-frame window / magno motion channel) so fast-mover descent is
  reliable, then re-run GATE 4 unchanged.
- **(C) Lean close as an honest negative.** SI's Section-1 contribution stands on PERCEPTION (foveal hybrid) +
  WORLD MODEL + perceived VALUE (0.91); explicitly do NOT claim a fully-learned perception-only PLAYER — report the
  perception-only control ceiling and the named velocity bottleneck. Cheapest; matches "lean close."

Recommendation: **(C) to bank the honest result now**, with **(B) as the one targeted experiment** if we want to
push SI's controller to close — it directly attacks the localized velocity bottleneck and reuses an already-validated
signal. (A) is the deepest but is really the deferred learned-tracker problem.
