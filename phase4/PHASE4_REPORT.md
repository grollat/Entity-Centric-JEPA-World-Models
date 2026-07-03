# Phase 4 — Space Invaders (the many-entities / dynamic-field game)

Port the full stack (Phase-0 perception → slot-JEPA → Phase-3 planning) to Space Invaders with ZERO game-specific
code on the model path; identify the capability the game forces the architecture to grow. Sim + value's terminal
win/lose are the ONLY game-specific code permitted.

## VERDICT: IN PROGRESS — Stage 0 DONE (sim), Stage 1 headline DONE (entity-vs-field = FIELD, from data).

## STAGE 0 — sim — DONE (`phase2/sim/space_invaders.py`, registered `GAMES['space_invaders']`)
Home-grown SI in the shared engine, matching the GameCore API (reset/step/info) so the front-end + world model read
it UNCHANGED. Player ship (LEFT/RIGHT + FIRE), a 4×6 alien FORMATION moving in LOCKSTEP (translate, step-down +
reverse at the edge, SPEED-UP as depleted), alien bombs (down), one player bullet (up), 3 destructible bunker
shields with lanes (the degrading `field`). Soft-colour hues added (render config, not model path). Axis-aligned ⇒
no heading (M2 pose OFF). **Balanced + winnable**: a competent dodging policy wins **11/16 (69%)**, mean score 22/24,
mean len 1588, with real variance (aliens-reach-bottom + bombed losses). Render verified (formation grid + bunkers +
ship + projectiles).

## STAGE 1 (headline) — entity-vs-FIELD decision = FIELD, decided from DATA — DONE
Two cheap prechecks, same answer:
- **Mover overflow:** 24–44 concurrent movers (aliens + projectiles) vs the 5–8 slot budget → overflows ~3–6×.
- **Zero-shot front-end transfer** (UNretrained Phase-0 proposer on SI): ship covered **100%**, bullet **100%**
  (continuants ENCODED) — but only **9% of the 24 aliens** covered (~2 salient), and only 4/8 detections fired.
⇒ the near-identical lockstep formation CANNOT be slots; it is the **forced capability = a dynamic structured FIELD
with salient-alien promotion** (front-end naturally keeps the salient entities — ship, bullet — and a tiny alien
subset). This is the Combat-analogue forced growth (Combat → orientation/efference; SI → moving field), decided
from data not fiat. No per-alien identity (identical → non-corrigible + unnecessary).
- **Honest gap:** zero-shot bombs 0% covered + under-firing (4/8) — small fast projectiles, the shell-like residual
  → the held-out RETRAIN (next) is the fix; the formation-overflow is structural, retrain won't change it.

## STAGE 1 — moving-field PRECHECK (cheapest-first, no model/training) — DONE (`phase4/field_precheck.py`)
The spec's gating question — does the static brick-field ρ track a TRANSLATING occupancy with just an offset, or
need a bespoke dynamic field? Answered structurally from the sim (12 episodes, 70.7k alien-frames). The formation
**FACTORIZES exactly**:
- **Rigid translation:** max|alien_pos − (canonical(r,c) ⊕ pose)| = 9.5e-7 px (FP zero) — every alien is the
  rest-frame cell plus one global offset.
- **Occupancy deletion-only:** 0 resurrection frames — identical to Breakout's brick dynamics.
- **Speed-up law:** |Δfx| = 0.900 + 1.800·depletion px/frame (linear acceleration as it thins).
- **Step-down quantum:** Δfy = 6.0 px at every reversal.
⇒ the moving field = **Breakout-static occupancy O (4×6=24 cells, deletion-only → REUSE the ρ deletion coupling
verbatim) ⊕ a 3-scalar global rigid pose (fx, fy, dir)** the predictor advances. ρ generalizes BY MOTION — the
cheapest possible dynamic extension, NOT a per-cell field. Gates the Stage-2 build: extend ρ, don't rebuild.

## STAGE 1 — foveal-role DE-RISK (cheapest-first, oracle sim) — DONE (`phase4/foveal_precheck.py`)
The deep claim: for identical objects, per-object IDENTITY is non-corrigible, but an OBJECTIVE-DEFINED ROLE is
well-posed by task GEOMETRY. Measured on 24 oracle episodes:
- **shoot-role** ("the alien my shot would hit" = nearest column, lowest alive): **x-ambiguous in 0.99%** of
  aligned frames — geometrically unique among 24 identical aliens, NO identity needed. Validity: fired-while-
  aligned hits an alien **77% in a clear lane** (48% raw — the rest is the ship's OWN bunker blocking the shot,
  a positioning concern for the controller, not a role error).
- **dodge-role** ("the nearest incoming bomb"): **100% recall** on lethal bombs (24/24), **median 42-frame lead
  time** → mis-focus on threats = 0%, ample headroom to act.
⇒ the foveal primitive is sound: attention-by-objective resolves the identical-object problem instead of fighting
it. Mis-focus baselines (shoot ~1%, dodge 0%) recorded — load-bearing for Stage 3.

## STAGE 1 — front-end RETRAIN incl. SI (bomb-coverage fix) — DONE (`proposer_si.pt`, `phase4/si_frontend.py`)
Retrained the proposer on 4 games (combat/pong/breakout/space_invaders), seeded + reproducible. Per-entity-type
coverage (the overall number hides the bomb):

| entity | random | active-play | role |
|--------|--------|-------------|------|
| bomb   | 82%    | 78%   | continuant — **FIXED (was 0% zero-shot)** |
| bullet | 95%    | 89%   | continuant ✓ |
| ship   | 34%    | 48%   | continuant — covered when moving (effector-backed, below) |
| alien  | 37%    | 36%   | FIELD — salient promotion (correct, NOT a coverage target) |

No-regression: combat 99%, pong 90% (breakout 73-77%, brick-spurious as before). Spurious 14-15%.

**The fix (R5 per-region normalization, spec-mandated).** Two failed retrains localized the problem precisely, then
`phase4/ev_diag.py` measured the evidence per type to set the fix from data (not guesswork):
- Magnitude-weighted coverage let the 24-alien FIELD dominate by cell COUNT and pulled all 8 keypoints onto it,
  starving the isolated continuants (and the other games' fields). Naive equalization instead dropped the tiny
  isolated movers (bullet/bomb). The diagnostic showed the continuants have the HIGHEST per-cell evidence and are
  MOTION-salient (ship/bullet/bomb 27-34% of max-motion vs the field's 13%), while the field is CHROMA-salient.
- Fix: gate coverage on MOTION-DOMINANT evidence (chroma ×2 not ×8) at the continuant/field gap → equal-per-cell
  spatial covering of the salient cells. A compact field is covered by a few keypoints, freeing the rest for the
  movers; "a small bomb counts as much as a big alien". Chroma keeps full weight in `spur` (still-entity validation).
- Render fix: ship val 255→220 — at max luminance green desaturates to WHITE (chroma 0 → invisible to the chroma
  channel when static); 220 keeps it green (chroma ~168) and detectable on still frames.

**Honest limit (banked, not a tuning miss).** A STATIC, isolated, low-motion entity that is chroma-SIMILAR to the
field (the ship vs the violet aliens) cannot be cleanly separated from that field by a single global evidence gate —
the gate that demotes the field also demotes the still ship; only spatial isolation distinguishes them, which the
proposer has no prior for. Resolution (matches Combat precedent, which seeded value/controller slots from true
positions): the ship is the EFFECTOR — its position is proprioceptive self-knowledge, so the Stage-3 controller
seeds the ship slot from proprioception and is not blocked by proposer ship-coverage. Ship perception is still
real (48% under play, by motion) — it's just not load-bearing for control.

## STAGE 1 — generalization checks (cheap, pre-Stage-2) — DONE (`phase4/generalization_checks.py`)
"Did SI-tuning cost generalization?" Two checks:
- **(a) Anti-scaffold — PASS.** SI detection does NOT depend on the hand-assigned distinct colours. Continuants
  hold under a UNIFORM hue (bomb 84/bullet 71/ship 45) AND under a chroma-free GRAYSCALE M1 (bomb 78/bullet 90/
  ship 42). The motion-dominant recipe made detection motion-driven; colours are cosmetic. (The ship-chroma render
  tweak isn't load-bearing under play either — motion covers the moving ship; chroma only helps the static case.)
- **(b) No-regression — PARTIAL, cost is specific.** Fast movers held everywhere (all balls 100%), but SLOW
  chroma-dependent continuants regressed under the motion-dominant gate: breakout PADDLE 100→70%, pong OPPONENT
  84→74% (combat 99→99). Same mechanism as the SI ship and the Phase-2 "still entity needs chroma" finding.
  Mitigations: `proposer.pt` (validated front-end) is UNTOUCHED on disk (SI saved to `proposer_si.pt`) → validated
  Phase-0/2 results stand; the regression lives only in the new 4-game checkpoint. And breakout's paddle is the
  EFFECTOR (proprioceptive) → not load-bearing for control; the pong opponent (74%) is the one real perception cost.
- **Resolution = TWO CHECKPOINTS (option A).** The density-normalized unification (B) was tried and is a clean
  NEGATIVE: dividing each cell's weight by local evidence density rewards ANY isolated evidence — including
  background-noise specks (low density → high weight) — so keypoints chase noise (spurious 70%) and BOTH the SI
  movers (ship 0 / bullet 6) and the slow continuants (breakout paddle 61) collapsed. Reverted. So: `proposer.pt`
  stays the validated 3-game front-end (untouched), `proposer_si.pt` is the motion-dominant 4-game front-end used
  ONLY by SI's downstream. Zero regression to the validated story; SI fully covered (bomb 78/bullet 89/ship 48).
  A per-game checkpoint is not game-specific CODE (the recipe is shared, game-general) — consistent with the
  existing `proposer_loo_*.pt`. The slow-continuant/field tension is a banked architectural limit, not a blocker.

## STAGE 2 — Part B: FOCUS-RECOVERY GATE (the reframe) — PASS (`phase4/focus_recovery.py`)
The Stage-1 slow-continuant "regression" (breakout paddle 100→70, pong opponent 84→74) is NOT a tuning bug: a
fixed-budget feed-forward detector cannot give UNIFORM coverage of a dense field AND every isolated slow
continuant. Peripheral coverage is SUPPOSED to be lossy (like human peripheral acuity); full accuracy is recovered
by FOVEATING the task-relevant object on demand. Tested by foveation = crop a window at the objective role location
+ MAGNIFY + re-detect, vs the global (peripheral) detection, on the unified `proposer_si`:

| role | peripheral | fovea=motion (proposer_si) | fovea=APPEARANCE (proposer.pt) |
|------|-----------|----------------------------|--------------------------------|
| pong opponent | 62% | 61% (flat) | **90% RECOVERS** |
| breakout paddle | 61% | 63% (flat) | **92% RECOVERS** |
| SI target alien | 15% | 46% (recovers) | **50% RECOVERS** |

**Result:** a MOTION fovea can't recover slow chroma continuants (magnifying a motionless blob doesn't help a
motion-biased read), but an APPEARANCE fovea recovers them fully (74→90, 70→92). ⇒ the regression DISSOLVES — it
was lossy-periphery-by-design. The resolution is the biologically-apt **magno periphery (motion, field-aware =
`proposer_si`) + parvo fovea (appearance = `proposer.pt`)**: the two checkpoints are not competing debt, they are
the magno and parvo channels of ONE foveal system. Unification goal reframed from "uniform coverage everywhere" to
"good gist + reliable focus everywhere" — achieved. Gate 1 PASS gates the rest of Stage 2. (Heuristic role-pointing;
the learned M4 attention policy that aims the fovea from the objective is Stage 3.)

## STAGE 2 — Part C: the SI WORLD MODEL (foveated-slot dynamics) — Gate 2 PASS (`phase4/si_world.py`, `si_world_eval.py`)
Trained an EntityJEPA on the `combat_vc_ori` recipe (stop-grad masked slot-JEPA align + motion-weighted recon +
VICReg; ori_head OFF — axis-aligned; variable_count for present/absent roles). Foveated-role slots (NS=7): ship
(effector) + nearest-incoming-bomb + bullet + the 4 lowest/front aliens (targets) — roles, not identities. Bound
from true role positions (oracle binding for training; perception validated in Stage 1 + the focus-recovery gate).
`entity_jepa_si.pt`. Rollout-vs-CV (horizon 12 frames, median px in 84-space; readout R² 0.99):

| slot | model | CV | verdict |
|------|-------|-----|---------|
| ship (all) | 3.9px | 8.4px | **BEATS CV 0.46×** — action-driven agency |
| bullet (all) | 22.6px | 53.9px | **BEATS CV 0.42×** |
| **alien @STEP-DOWN** | **4.2px** | **6.5px** | **BEATS CV 0.65×** — the formation-step result |
| bomb / alien (all) | — | ~0px | CV-optimal (predominantly straight ballistic / lockstep) |

The predictor beats CV exactly where CV is WRONG — the action-driven ship, the bullet, and the **formation
collective step-down/reversal** (the dynamic-field event that distinguishes SI from Breakout's STATIC field — the
spec's key new test). On pure straight-line ballistic windows CV is optimal and a learned model can only add noise
(the honest, correct behaviour, isolated by the step-down split — same logic as the Breakout bounce analysis).
**Gate 4 (no-regression):** SI is a SEPARATE checkpoint and EntityJEPA's SI-relevant flags are the existing
defaults → the combat/pong world models are untouched (closed-game G-pred holds trivially).

**Remaining Part C (follow-on):** (i) the COARSE occupancy FIELD (moving-ρ = static O ⊕ pose) as the formation
GIST for the value/controller — the current model represents the formation via foveated alien SLOTS (which already
capture the step-down); the ρ-occupancy gist is the richer representation Stage 3 reads. (ii) the COLLISION
occurrents (bullet→alien destroy, bomb→ship/shield) validated by a presence/termination head over the rollout —
the combat precedent flagged this as the precision-capped hard boundary. Both are substantial; the core dynamics
(foveated slots beat CV on the formation step + ship agency) are banked.

## STAGE 3 — Part B: the OPTIMISTIC CLOSED-LOOP CONTROLLER — THE MODEL PLAYS SI (`phase4/si_control.py`)
Transplant of the Phase-3 optimistic controller to SI's VERTICAL geometry (no open-loop precision wall): reactive,
no per-step rollout, re-decides each frame on the goal-foveated roles — foveated THREAT (dodge_target) dominates
(survival first: commit to the nearest safe column), then foveated TARGET (nearest alien) with LEADING (aim where
it will be when a vertical shot arrives) + a clean-lane fire gate (don't waste shots eroding a bunker). Bench (40
games, robust across 3 seed ranges = 90 games):

| policy | won | mean-score | got-hit |
|--------|-----|-----------|---------|
| random | 25% | 19.6/24 | 62% |
| dodge baseline | 2-7% | 13/24 | ~92% |
| **optimistic (model)** | **100%** | **24.0/24** | **0%** |

**The model plays Space Invaders** — clears every formation, never bombed, vs a 2-7% reactive floor — the cleanest
"model plays" case (vertical aiming sidesteps the precision wall that capped Combat). The decisive pieces, all
acting on identity-free geometric roles: proactive dodge (commit to a safe column, no drift-back), lane-timing
(the formation's translation brings every column over a firing lane), and **leading** (the controller's prediction
of the target's motion — without it, fast endgame aliens are unhittable and it stalls at 22.6/24).
**Mis-focus is load-bearing (sweep):** perception noise σ on the foveated target/threat — 100% at σ≤6px (the
Stage-1 covered-entity precision is ~2-3px → in the 100% zone), 98% at 10px, 92% at 16px. GRACEFUL degradation,
not a cliff — the closed-loop correction + vertical aiming tolerate focus error (the precision-wall-free property).

**Sim rebalance (legitimate — sim is game-specific).** The Stage-0 "69% winnable" claim was wrong: at the original
config NO policy wins (every death is BOMBED, and the speed-up `1+2·depletion` made clearing ACCELERATE the loss).
Fixed to match the spec's winnable premise: `speedup` 2.0→0.6, `lives` 1→3 (classic SI — one bomb hit ≠ game over),
`bomb_every` 38→48. Now the game requires competent play (dodge 2-7%, random 25%) and the controller solves it.

## STAGE 3 — Part A value V(s) + M4 LEARNED ATTENTION (replaces the geometric fovea rule) — DONE (`phase4/si_attention.py`)
The geometric fovea (nearest-column alien / nearest-incoming bomb) is SI-specific scaffolding. Replaced by a LEARNED
attention policy keyed on the objective: a win-probability V(s) with a multi-head ATTENTION bottleneck over candidate
entities (general features: position, velocity, coarse type) + a coarse FIELD gist (formation distance-to-bottom /
extent / depletion). The attention is trained ONLY by the value objective (win/lose) — so it LEARNS which entities
matter; the FOVEA is read off it (highest-attention alien = shoot target, highest-attention bomb = threat). No
geometric targeting rule; the only game-specific bit is the action mapping (fire↑ / dodge), which the spec permits.
- **Value gates PASS:** MC then stop-grad TD (mandatory), exploratory data (4 policies → 50/30 win/lose). AUC 0.92
  (MC) / 0.89 (TD), std(V) 0.24-0.37 (not collapsed).
- **The learned fovea PLAYS:** controller driven ONLY by the learned attention (no geometric rule) — WON **95%**
  (24 wins→ score 23.2/24, got-hit 5%) vs geometric-rule 100% vs random 25%. TD was decisive (MC-only 82%/18%-hit →
  MC→TD 95%/5%-hit — sharpening V near impact tightened the threat attention). The 5-pt gap to the geometric oracle
  IS the learned mis-focus rate (load-bearing, as predicted). ⇒ the fovea can be LEARNED from the objective alone,
  near-matching the hand rule — the game-specific targeting is dissolved.

## PERCEPTION-ONLY CONTROLLER (the four-scaffold removal) — Stage-1 foundation PRECHECK PASS (`phase4/si_perceived_value.py`)
Audit (grollat): the Stage-3 controller above is still SCAFFOLDED — (1) oracle perception (value/attention read
g.info() true state + sim-config velocities + oracle types), (2) ANALYTIC leading (intercept from sim config, not
the world model), (3) hand-coded action logic (if threat:dodge else aim+fire), (4) fixed-candidate attention (can
re-rank but not RECRUIT). Goal: perception-only, value-inferred action, surprise+objective attention that recruits
slots. Governing invariant: the model path may read ONLY perceived slots/field/pose — "if g.info() were deleted,
would it still run?" The `si_play_gif.py` clip is now caveated as a scaffolded precheck (oracle positions + analytic
leading), not the perception-only demo.
- **First decisive gate — does V hold AUC on PERCEIVED inputs?** PERCEIVED state = proposer DETECTIONS (jittery
  position, presence, 16-d appearance `e` = perceived type, velocity from frame ASSOCIATION) + a field gist from the
  M1 EVIDENCE map (motion ∪ chroma stats — the perceptual field, not oracle counts). Trained on win/lose only.
  **Result: perceived MC AUC 0.91 — MATCHES the oracle reference (0.89-0.92).** ⇒ V survives perception; the
  perception-only foundation is VIABLE (the key risk, cleared). Caveat: TD COLLAPSED on perceived inputs (AUC 0.80,
  std 0.05 — noisier state → stop-grad bootstrap drifts to a constant); MC is robust, TD needs a target-net/smaller-n
  on perceived inputs. Use MC for the perception-only value.
- **Stage-1 mechanism #1 — SURPRISE-DRIVEN RECRUITMENT (`phase4/si_recruit.py`), surprise half GREEN, selection
  needs the objective.** Test: bind the tracked set WITHOUT the bomb, is the bomb the surprise peak + does recruiting
  there localize it? (i) The DECODER-reconstruction ε (input − decoder(slots)) FAILED — too coarse, ε high even at
  the bound ship (ratio 0.72). Negative banked. (ii) UNEXPLAINED-MOTION surprise (motion·(1−slot-mask)) WORKS: ε(unbound
  bomb)/ε(bound ship) = **4.1×, 100% of frames** — surprise correctly marks the entity that is NOT a slot, evidence-
  gate fires 100%. (iii) BUT the surprise peak is the bomb only **49%** — the bomb, the bullet, and trailing aliens
  are ALL isolated unexplained movers, so a purely bottom-up signal can't single out the threat (a density mask made
  it worse, 32% — confirming it's not separable bottom-up). ⇒ the bottom-up surprise is validated; selecting the
  task-relevant surprise needs the OBJECTIVE term (priority = surprise + V-relevance) — the next integration step,
  which the distractor test then builds on. (Also: the "field carries the bulk" needs the moving-ρ field to explain
  the formation's motion, else the unmodeled formation competes as surprise — a known deferred dependency.)
- **Stage-1 priority map = surprise × value-objective (`phase4/si_priority.py`) — NEGATIVE, one-step diagnostic.**
  Plan (grollat): the objective signal is already in hand (the perceived value-attention, AUC 0.91) → priority =
  ε × value-attention; test selection ↑ AND distractor-resistance together (one term, double duty). RESULT: REFUTED.
  Per-candidate bomb selection — surprise alone **84%**, value-ATTENTION alone **1%**, value-SENSITIVITY (∂V/∂cand)
  **0%**; combining either with surprise HURTS (84→55% / 34%). The win-prob value gives NO usable per-candidate
  threat signal. Structural cause: with **3 lives** no single bomb is win-decisive, so V leans on the FIELD GIST
  (formation distance-to-bottom) and its per-candidate attention/sensitivity is diffuse — it never learned "the
  bomb is the threat." ⇒ the foveation objective must be a SHORT-HORIZON threat/reward signal (the local value
  SWING δ — "will I get hit / lose a life / can I score"), NOT the long-horizon win-prob. That is exactly what TD
  captures (and TD COLLAPSED on perceived inputs) — so the crux to solve next is a stable short-horizon objective
  on perceived inputs (target-net TD / a per-life or swing head), then priority = surprise × that. Surprise (bottom-
  up) is validated and strong (84%); the objective term is the open problem, now precisely localized.
- **GATE 1 (objective, idea-check) — PASS (`phase4/si_counterfactual.py`).** The fix the prior negative pointed to:
  objective = per-entity COUNTERFACTUAL short-horizon reward `sal(e)=R(act on e)−R(ignore e)` on intermediate reward
  (Δscore − 8·Δlives), rolled k=44 frames, IGNORE = passive default (so e's consequence shows; the reward-optimal
  policy makes saliency vanish), e isolated (others removed, spawns off), "act" = best of a small action set (reward
  decides, NOT a geometric dodge). Idea-check with a TRUE-SIM rollout (cheapest validation of the FORMULATION before
  the perceived version): top-saliency entity IS the lethal threat **79%** — vs surprise 49% / value-attention 1% /
  geometric ~100%. ⇒ the counterfactual-reward objective WORKS where the win-prob value failed; the formulation is
  validated. (Harness fix: needed an EXPOSED ship — the dodging controller avoids threats, so data-gen uses the
  non-dodging policy; horizon k must ≈ a bomb's fall time.) NEXT: the perception-only GATE-1 (roll the WORLD MODEL on
  perceived slots + evaluate the reward on the predicted state), then GATE 2 priority = ε surprise × this saliency.
- **GATE 1 PERCEIVED sub-gate — PASS (`phase4/si_cf_perceived.py`).** The full perception-only objective: roll the
  si_world PREDICTOR on bound slots (not the true sim), reward = SOFT COLLISION on DECODED positions
  `R(act)=−8·exp(−d_min²/2·7²)` (an almost-hit still drops reward → the precision cap is OK by design). sal(e) =
  max_act R(act)−R(NOOP) on the {ship,e}-isolated scene (present-mask + e_∅). Threat selection: **variant A (oracle
  seed, isolates the rollout) 98%; variant B (PERCEIVED seed = proposer detections, full perception-only path)
  81%** — both ≫ surprise 49%, B near the 79% reference. The ~17-pt A→B gap is the honest perception cost (jittery/
  missing detections); soft-collision confirmed working (high selection despite the ~24px rollout precision). ⇒ the
  objective crux that killed the win-prob value is SOLVED perception-only. GATE 1 GREEN.
- **GATE 2 — priority map = ε surprise × counterfactual-saliency → select + recruit — GREEN on WIRING, AMBER on both
  claims (`phase4/si_gate2.py`; corrected after grollat review — the earlier "PASS/HELPS/recruitment" was over-stated).**
  - SELECTION is NEUTRAL, not improved: surprise 74% / saliency 76% / priority 75% — all within a point on the same
    eval; priority is actually BELOW saliency-alone. NO synergy, no harm. The "HELPS (≥ both)" flag was an artifact of
    a −0.02·tot slack. The genuinely claimable result: the catastrophic **84→55 drop that value-attention caused is
    gone** — a REAL objective no longer drags selection down. Selection is set by either signal alone at ~75% (the
    perception ceiling); the priority map must earn its keep via recruitment + distractor suppression, NOT selection.
  - RECRUITMENT is NOT yet demonstrated as a persistent slot. The "73% / 1.6px" is a PROXY: recruit_ok = (priority
    picked the bomb) ∧ (a detection exists) ∧ (surprise>0.05) ≈ the selection rate gated by "has surprise" — not an
    independent result. The 1.6px is the PROPOSER's detection accuracy near the bomb, NOT a bound slot localizing
    after recruitment; and the bomb is forced unbound by hand (fpres[1]=0,fpres[2]=0). A true demo needs a variable-
    count slot INSTANTIATING (presence head on) and the new slot PERSISTING + tracked by the world model across
    subsequent frames. TODO before claiming recruitment.
  - PERCEPTION-ONLY DEBT (flag for GATE 5 grep-clean): the candidate set is `cf.candidates(g)` = g.info() (oracle
    ENUMERATION; seeds are perceived but the LIST is oracle); the surprise tracked-set uses oracle `w._slots(g)`. Both
    fail "delete g.info() and it still runs" — real scaffolds on the model path (OK as a gate harness, not deployed).
  (Bug caught en route: surprise_map needs the frame STACK not a single frame; selection metric needed an all-zero
  guard.) Net: mechanism wired + the value-attention regression dissolved; selection-neutral; recruitment unproven.
- **GATE 3 — distractor resistance / return-to-goal — PASS (`phase4/si_gate3.py`).** Temporal attention:
  prio(e,t) = persistent saliency(e) + TRANSIENT surprise-boost(e,t) − inhibition-of-return(e,t). On real threat-
  frames, inject an OVERWHELMING irrelevant distractor (5× surprise, ZERO counterfactual saliency): it CAPTURES the
  fovea briefly (orienting) 100%, capture is BRIEF (≤2 frames) 100%, attention RETURNS to the goal (the bomb) 100%
  — the persistent objective drives steady-state, surprise only perturbs (boost decays + IOR suppresses the dismissed
  distractor). The pure product never even orients (0% — trivially resistant but no orienting reflex). ⇒ surprise
  orients, objective drives. (Controlled demo + magnitude-matching needed; real stress-test = Section-2 real vision.)
  STATUS: GATE 1 GREEN (objective solved, perceived 81%); GATE 2 wiring green but selection-NEUTRAL + recruitment
  UNPROVEN-as-a-persistent-slot (see GATE 2); GATE 3 GREEN as a controlled capture-then-return demo. The attention
  machinery is wired and the objective is validated; recruitment-as-a-persistent-slot + the g.info() harness
  scaffolds remain TODO before the claims are fully earned.
- **GATE 3.5 — emergent transient via PREDICTIVE ε = RED (world-model precision bottleneck); regime-switch + measured
  constants stand (`phase4/si_gate35.py`; corrected after grollat audit — the first "65% drop" was TAUTOLOGICAL).**
  The first cut's ε-drop used `surprise_map` = masked frame-difference (`|Δframe|·(1−gaussian mask)`), NOT a predictive
  residual — so "binding explains→ε drops" was really "binding masks→ε drops", governed by the un-eliminated mask-σ;
  65%/100% was automatic. The GENUINE predictive ε = observed motion − world-model-PREDICTED motion, horizon sweep:
  | horizon | ε_unbound (motion) | ε_bound (residual) | drop |
  |---|---|---|---|
  | 3f | 2.73px | 7.24px | −165% |  | 12f | 10.92 | 15.49 | −42% |  | 18f | 16.38 | 17.25 | −5% |  | 24f | 21.84 | 16.94 | +22% |
  The predictive ε only goes POSITIVE at ~24 frames, weakly (+22%, residual ~17px) — the world-model rollout error
  grows ~1px/frame, so its bomb prediction is WORSE than no-motion until the displacement overtakes the noise. ⇒ the
  clean "ε collapses on binding" does NOT hold at the current world-model precision — **the project's long-standing
  rollout-precision limit is the bottleneck.** Honest scope: the REGIME-SWITCH reframe is sound and the MEASURED
  constants stand (below); capture-then-RETURN can still emerge from the regime switch alone (bound→saliency≈0→return,
  the predictive-ε-drop being a 2nd weak mechanism), but per the bar ("PASS requires predictive ε") the emergent
  transient is RED. STOP-at-red: the genuine emergent transient needs a tighter world-model rollout (the deferred
  collision-occurrent / precision work) before it passes.
  The multiplicative(G2)/additive(G3) dispute dissolves by REGIME-SWITCHING on bound-ness:
  UNBOUND candidate (no slot → no rollout) → only signal is SURPRISE ε → drives ORIENTING/recruitment; BOUND
  candidate → counterfactual SALIENCY → drives SELECTION; cross-regime resolved by a one-fixation orienting BUDGET,
  not unit-scaling. CONSTANTS now measured/derived (no hand numbers): σ=1.3px (readout decode error) / ε-floor=0.095
  (ε over explained regions) / LIFE_PEN=8.0 (24 clearable ÷ 3 lives — the no-hand-constant discipline CONFIRMED the
  original 8 was principled) / horizon=58 frames (measured bomb lifetime). EMERGENT TRANSIENT: ε(bomb UNBOUND) 0.725
  → ε(bomb BOUND) 0.252 = **65% drop, 100% of frames** — binding explains the region → ε collapses endogenously →
  the entity leaves the orienting regime; capture-then-return falls out of the regime switch + this ε-drop with NO
  GAIN/IOR/decay. **Honest scope:** (i) the ε-drop is MASK-based (surprise_map masks bound-slot regions) — a proxy
  for "explained by the world-model prediction"; the deeper predictive ε is more faithful. (ii) The CORE (constants +
  ε-drop) is shown; the FULL reconciled regime-switched LOOP run end-to-end + per-stage (early/mid/late) re-validation
  of GATE 2 selection + GATE 3 capture-then-return under the one rule is still TODO (blocks GATE 4).
- **REMAINING (multi-session):** GATE 3.5-full (reconciled loop + per-stage re-validation) → GATE 4 AWR policy
  (action from V, act-biased, emergent leading) · GATE 5 grep-clean e2e vs geometric(100%)+oracle-attn(95%) · GATE 6
  transfer to Combat.
  [legacy note] priority map (ε surprise × counterfactual
  peak → update-or-RECRUIT (variable-count binder, evidence-gated, bounded) + transient-surprise decay / IOR
  (distractor return-to-goal). Stage 2 — AWR learned policy (action inferred from V, optimistic/act-biased, NO
  laziness — not the vmpc freeze), emergent leading (ablate the kinematic helper). Stage 3 — end-to-end, grep-clean
  (no g.info/sim-config/shoot_target/dodge_target/intercept in the control path), benched vs geometric (100%) +
  oracle-attention (95%). Then transfer (same controller on Combat) = the real proof the scaffolding is gone.

## STAGE 3 — visualization (`phase4/si_play_gif.py` → `results/space_invaders_play.{gif,mp4}`)
The model clearing a formation (24/24), showing the foveal hybrid: a translucent FIELD box (formation gist), the
few FOVEATED SLOT marks DECODED FROM THE WORLD-MODEL LATENT (bind_cond → readout R, R²0.99 — what the model
localizes, not true positions), a cyan FOVEA spotlight on the foveated TARGET (the alien it aims at, with the
leading line) + a red FOVEA box on the foveated THREAT (the bomb it dodges), and a magnified foveal-view inset.
The fovea tracks where attention is each frame, driven by the objective — goal-directed attention made visible.

## NEXT
- Stage 2: world model — moving field = static O ⊕ 3-dim global pose (precheck banked); foveated slots roll forward
  as entities; projectile collisions; closed-game no-regression. Wire the foveated hybrid (field gist + role slots).
- Stage 3: value V(s) + optimistic closed-loop controller (vertical aiming sidesteps precision); ship as effector.
- Stage 2: world model — formation collective motion (translate/step/speed-up), dynamic field coupling (moving
  brick-field), projectile collisions; closed-game no-regression.
- Stage 3: value V(s) + optimistic closed-loop controller (vertical aiming sidesteps the precision wall) — the
  "model plays" second game. BFO scorecard.
