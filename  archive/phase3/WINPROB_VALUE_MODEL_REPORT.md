# Win-probability value model V(s) + swing δ_t — Report

Rung 1 of Phase 3 (planning). `V(s_t)`=self-supervised win-prob from terminal win/loss on the FROZEN slot-state
latent; `δ_t=V(s_{t+1})−V(s_t)`=moment-importance (= the TD signal). EVALUATOR, not a controller (V→MPC = next rung).

## VERDICT: Rung 1 COMPLETE — PASS. The win-probability value model V(s) is HONEST on Pong AND Combat (predicts
above chance, not collapsed, swings δ_t land on real pivotal events ≫ random). Pong needs score-context; Combat
raw suffices (shells-in-state register hits) so the rollout-augmentation didn't add (anticipation untested). Full
verdict + nuances at the bottom. δ_t is ready as the moment-importance signal for the next rung.

## Step 0.5 / GATE 0 — data audit (the pre-registered ABORT gate) — **PASS** (`data_audit.py`)
Caught + fixed two degeneracies before spending the build (the gate working as intended):
- **Pong** raw (two competent paddles) → 0-0 infinite rally, 100% draws. FIX = faster ball (4.8) + smaller
  paddle (18) + player-noise 0.30 vs the default tracker opponent → **70% decisive, 46% win-rate, 57% close**.
- **Combat** raw (aim vs engaged) → 90% player-win, mostly 1-0. FIX = aim-noise 0.60 → **66% decisive, 66%
  win-rate, 100% margin≤1**. Low-scoring (≈0.6 hits/game) ⇒ a SINGLE decisive hit per game = the pivotal event
  (clean for Gate 3); plenty of outcome variance (34% losses + draws) ⇒ not the degenerate all-wins abort case.

### Terminal label Y (defined now)
- **Pong:** first-to-3 points (or higher score at max_steps 2500). `Y=1` iff `score_me>score_opp`; ties=draw (excluded).
- **Combat:** first-to-2 hits (or higher score at max_steps 600), engaged opponent. `Y=1` iff `score_me>score_opp`.

### Balanced data policy (π_data — V is conditioned on THIS)
- Pong: `PongConfig(ball_speed=4.8, paddle_h=18)`, player = noisy(0.30) ball-tracker vs default tracker opp.
- Combat: `CombatConfig(opp_fire_every=18, opp_fire_cone=0.25)`, player = aim policy + N(0,0.60) aim-noise.

### Pre-registered EVAL-ONLY pivotal-event list (FIXED — no post-hoc additions; Gate 3 ground truth)
- **Both:** a SCORE CHANGE (point/hit landed — for me ↑ or against me ↓); a LEAD CHANGE (sign of score-diff flips).
- **Combat also:** a DECISIVE DODGE/ESCAPE (an enemy shell passes within `< shell+tank` of the player without a
  hit in the next ≤3 frames while the player is moving). [death = N/A: Combat has no death, hits are the events.]
These are logged per frame, NEVER fed to V; used only to score Gate 3 with a ±w-frame match window.

## Step 0 — Markov order (pick k) — **DONE: k=2** (`step0_markov.py`)
Next-latent 1-step error vs window w (Ridge, true-position-bound latents to isolate representation from perception):
| w | Pong R² | Pong ΔMSE | Combat R² | Combat ΔMSE |
|---|---|---|---|---|
| 1 | +0.992 | — | +0.975 | — |
| 2 | +0.993 | −15% | +0.980 | −20% |
| 3 | +0.994 | −8% | +0.982 | −9% |
| 4 | +0.994 | −6% | +0.983 | −6% |
SUBTLE: the latent is ALREADY nearly Markov at w=1 — `bind_cond` encodes a STACK of 4 frames, so velocity is
already in `z_t` (not a true single-frame state). The marginal gain confirms residual 2nd-order structure: w=2
cuts error 15–20%, then plateaus (8%/6%). ⇒ **k=2** for both games (V-state `W_t=(s_{t-1},s_t)`; matches the
predictor's w=2 design). k will stay a knob; V-quality vs k reported at Gate 1.
## Steps 1–2 — value head + Pong Monte-Carlo de-risk — **PASS** (`value_model.py`)
`V_θ(W_t)=σ(MLP)` on the FROZEN k=2 latent window, trained by `BCE(V_θ(W_t), sg[Y])` (MC, fully-detached target →
collapse-proof, no bootstrap). True-position-bound pong latents (isolates V-learning from perception). 78 train /
40 test episodes. Reported TWO states (spec-literal latent-only vs the missing-context fix):
| state | Gate 1 AUC / matched-t | decisive>close sharpen | Gate 2 std(V) | Gate 3 prec/rec vs random(±3) |
|---|---|---|---|---|
| latent-only (k=2) | 0.609 / 0.599 | 0.199 < 0.225 ✗ | 0.118 ✓ | 0.30 / 0.74  vs 0.12 (**2.6×**) |
| latent + [score,time] | **0.653 / 0.636** | **0.468 > 0.307 ✓** | 0.260 ✓ | 0.21 / 0.71  vs 0.12 (1.75×) |
**Gate 2 PASS** (std≫0, not collapsed). **Gate 3 PASS** (decisive gate — top-|δ| swings land on the actual points:
recall 0.71–0.74, precision 1.75–2.6× random — the δ signal finds pivotal events from entity dynamics). **Gate 1
weak-but-honest**: AUC 0.61→0.65 above chance (0.5), clock-robust (matched-time AUC ≈ overall). The latent-only
state can't predict the GAME winner well — single-frame Pong win-prob is inherently hard (one point ≠ a game) AND
the score is hidden → the MISSING-CONTEXT case the spec pre-registered; adding [score,time] lifts AUC and flips the
decisive>close sharpening the correct way (the clock-hardened check). Latent-only has CLEANER swings (2.6× vs 1.75×
— +context adds smooth time-drift). ⇒ the V-learning pipeline is SOUND (trains, no collapse, swings honest); a
later Combat failure is now attributable to representation, not TD-code. Invariants confirmed: loss=BCE,
MC target fully detached (`sg[Y]`), window used consistently, on-policy.

## Step 3 — Pong TD + stop-grad — **PASS** (`value_model.py`, `train_td`)
n-step TD `y_t = Y if past-terminal else V_θ̄(W_{t+n})`, target fully detached (`torch.no_grad`). Results:
| trainer | latent-only AUC | +[score,time] AUC | std(V) (collapse check) |
|---|---|---|---|
| MC (reference) | 0.61 | 0.653 | 0.25 |
| TD(0)+stopgrad | 0.585 | 0.51–0.61 | 0.07–0.17 (>0 ✓) |
| TD(16-step)+stopgrad | — | **0.669** | 0.21 (>0 ✓) |
KEY: **TD+stop-grad is COLLAPSE-FREE in every case** (std≫0 — the mandatory invariant; the un-detached
`(V(W_{t+1})−V(W_t))²` would go flat). TD(0) propagates the terminal Y back slowly over 324-step Pong episodes
(+context AUC sags to ~0.55) → the spec's pre-registered remedy applies: **n-step (16) RECOVERS** full V-quality
(0.669 ≈ MC). Gates 1–3 pass under TD(n-step). Invariant confirmed: stop-gradient ON THE TARGET, BCE, on-policy.

## Steps 4–5 — Combat raw vs rollout-augmented — **PASS (V honest); rollout-hypothesis REFUTED** (`combat_value.py`)
4-entity VC slot-state [player, enemy, my-shell, enemy-shell], k=2; 80 train / 35 test; win-rate 0.65; ~1 event/ep.
| Combat (MC) | Gate 1 AUC / matched-t | Gate 2 std | Gate 3 prec / recall vs random (±3) |
|---|---|---|---|
| RAW (positions+shells) | **0.783 / 0.784** | 0.341 ✓ | 0.05 / **0.80** vs 0.01 (5×) |
| ROLLOUT-augmented | 0.786 / 0.788 | 0.353 ✓ | 0.03 / 0.74 vs 0.01 |
**Gate 1 PASS** (AUC 0.78 — STRONGER than Pong; clock-robust, matched-time ≈ overall; positional advantage
predicts the single decisive hit well). **Gate 2 PASS** (std 0.34). **Gate 3 PASS for RAW** (recall 0.80, 5×-random
precision — precision is mechanically low ONLY because events are sparse ~1/ep). (decisive>close sharpening = N/A:
all Combat margins are 1, no margin≥2 games.)
**PRE-REGISTERED PREDICTION REFUTED:** raw is NOT occurrent-blind and rollout does NOT improve it (≈identical,
recall 0.80 vs 0.74). MECHANISM (honest): the slot-state INCLUDES shell positions → a hit (shell coincident with a
tank) is observable AT the hit-frame, so the swing registers it without lookahead. No contradiction with the BFO
card (which said FORECASTING a hit ahead reads ≈chance): Gate 3's ±3 window tests REGISTRATION (reactive), not
ANTICIPATION. The rollout's real potential value = swinging EARLIER than the hit — NOT isolated by this window
(a clean refinement: measure swing lead-time raw vs rollout). ⇒ raw suffices for an honest value model; the
rollout's anticipation benefit is untested, not disproven.

## VERDICT (Rung 1) — PASS: the win-probability value model is HONEST on both games.
- Pipeline sound (Pong de-risk: MC + TD+stopgrad collapse-free, n-step recovers). V predicts the outcome above
  chance (Pong 0.65 w/ score-context; Combat 0.78), is NOT collapsed (std 0.12–0.35), and its swings δ_t land on
  real pivotal events well above random (Pong points recall 0.71–0.74 / 2.6×; Combat hits recall 0.80 / 5×).
- Honest nuances recorded: Pong needs the score as Markov context (latent-only is positional-only); Combat raw
  already registers hits (shells-in-state) so the rollout-augmentation didn't add — anticipation (earlier swings)
  is the untested refinement. δ_t is ready as the moment-importance signal for the NEXT rung (segmentation / V→MPC).

## ADDENDUM — V→controller closed-loop probe (`play_loop.py`) — HONEST NEGATIVE (the pre-registered handoff)
1-step value-MPC: for each action the predictor imagines ŝ'(a), V scores it, EXECUTE argmax_a V(ŝ'(a)) (true-pos
state; no aim policy). **FAILS: V-MPC won 2/30 (≈ random 4/30, ≪ aim 22/30), got hit 14×, fired 7% but hit ~none.**
depth=4 worse (1/30, rollout drift). Diagnostic REFUTED "predictor ignores action": actions DO produce real
V-spread (0.15) + predicted-state diff (0.098) — choices differentiated but BAD. ROOT CAUSE = the **evaluator→
controller distribution mismatch the spec pre-registered**: V=P(win|s, π_data=aim); greedy argmax-V drives the
agent OFF the aim distribution where V is unreliable AND exploits V's overestimation. ⇒ V honest as an EVALUATOR
(Rung 1 ✓), NOT a controller off-the-shelf. **FIX = on-policy value learning** (fitted value iteration / self-play:
play with current V-MPC → label by outcome → refit V on THOSE states → iterate). Exactly why the spec scoped the
controller as a SEPARATE later rung.

### ORACLE 2×2 (transition × value) + STAGE-1 heading-fix — `play_loop.py`, `heading_fix.py`
2×2 (depth14/first-to-1/n12): oracle_both (TRUE sim + heading heuristic) **10/0/2** (=aim); oracle_rollout (TRUE sim
+ learned V) 3/3/6; oracle_v (world-model + position-oracle) 3/6/3; vmpc 1/7/4; random 2/6/4. DECISIVE oracle_rollout(3)
vs oracle_both(10), SAME true transition → the VALUE is the wall (NOT rollout precision — perfect sim didn't rescue;
NOT off-policy generic). Learned V is HEADING-BLIND (VC latent heading R²≈0).
STAGE-1 heading-fix: appended FULL disambiguated heading [cosθ,sinθ] (player+enemy) to V's state (264-d), retrained.
**GATE 1 FAILS**: oracle_rollout (true-sim + heading-aware V) **2/6/4 — did NOT jump**; AUC even DROPPED 0.78→0.71.
Cheap re-diagnosis (aim-error in aim-policy data): player median 11°, 80% well-aimed, 0% badly-aimed; winners 13° ≈
losers 12° ⇒ the player is ALWAYS aimed and aiming doesn't separate the outcome → NO un-aimed-and-lost states for V
to learn aiming's value. Heading-in-input is useless without aiming VARIANCE. ⇒ FIX = heading-in-state (necessary,
done) + AIMING-VARIED DATA (the un-aimed→lose counterfactuals the aim-policy hid).
**AIMING-VARIED-DATA FIX (cheap, OFF-POLICY — NOT self-play; grollat's correction):** the need is aiming VARIATION,
not on-policy self-play. Per-step zero-mean turn-noise FAILED (averages out → still 97% aimed). Per-EPISODE sustained
aim-BIAS (half aimed→win, half mis-aimed→lose) → data now has winners 12° vs losers 50° (aiming SEPARATES outcome ✓).
Retrained heading-V: **AUC 0.78→0.852**; **oracle_rollout (true-sim + heading-aware V) jumped 2→5 (LOSING 2/6 →
WINNING 5/2)**. ⇒ diagnosis VALIDATED, self-play NOT needed (optional sharpener). PARTIAL (5 vs oracle_both 10): two
LAYERED residuals — (1) value still less sharp than the hand heuristic; (2) the world-model ROLLOUT precision is now
the BINDING wall for the DEPLOYABLE controller: **vmpc (world-model) STILL 0/7 vs oracle_rollout (true sim) 5/2** —
grollat's ORIGINAL precision bet, masked earlier by the bigger heading-blind-value wall.
**VALUE-SHARPEN (wider balanced data + TD-16):** winners 13° vs losers 59°; AUC **0.85→0.92** (MC 0.915/TD 0.921).
2×2 (n12,depth14): oracle_both held **10/0** (canary clean); **oracle_rollout ~5/12 (5W/3L winning) — PLATEAUED, did
NOT climb to 10 despite AUC↑**; **vmpc STILL 0/12**. TWO DIAGNOSES (one run): (1) vmpc 0 despite AUC 0.92 ⇒ the
DEPLOYABLE gap is PURELY the world-model ROLLOUT precision (#2 — the 60.3px wall scoped to tool-augmentation);
(2) oracle_rollout plateau at ~5 (not prediction/AUC, not data/canary-held) ⇒ residual = value ACTION-RESOLUTION
(greedy argmax over learned V ranks aiming less crisply than the hand heuristic).
**PART III CLAIM (truthful, achieved):** the learned value + world-model PLANNING stack plays a WINNING game given a
good-enough transition (oracle_rollout 5W/3L, my-hits 5 vs got-hit 3, ≫ random 2/6); the fully-deployable controller
is bounded by the known rollout-precision limit (vmpc 0). Data-widening PLATEAUED below oracle_both ⇒ self-play
(on-policy sharpening) is NOW the legitimate marginal step to close 5→10, not a reflex.

### REFRAME — precision was NOT the deployable wall; the CONTROLLER was (`optimistic_ctrl.py`)
TELL (grollat, from the GIF — the model HOLDS): oracle_rollout with a PERFECT transition still caps 5/10 + passive
→ a precise crystal ball doesn't convert ⇒ the greedy-argmax-V-over-rollout rule fires only if the rollout CONFIRMS
a clean hit (which an imprecise rollout never does) → it holds and draws. STAGE 1 = optimistic, closed-loop,
act-biased rule on the OBSERVED state (turn to reduce observed aim-error, FIRE when ROUGHLY aligned within permissive
τ, rough dodge, re-decide every frame, NO laziness). **Wins ~9/12 (18/24) on the SAME imprecise setting that gave
vmpc 0/12** — next to the oracle_both ceiling (10). τ sweep: even strict 3° wins 16/24, permissive 18/24. Per-shot
hit only 3–7% (rough precision barely above chance) yet fast self-correction converts → HONEST FLOOR met. ⇒
OVERTURNS "deployable gap = rollout precision" (conditional on the open-loop pessimistic controller). **HEADLINE: a
fast, optimistic, self-correcting action selector beats a precise open-loop rollout — closed-loop feedback
substitutes for forward-model precision.** Stage-1 = hand-rules on observed state (proves controller-was-the-wall,
not yet V/world-model).
### STAGE 2 — LEARNED policy = the deployable "THE MODEL PLAYS" result (`stage2_policy.py`) — GATE 2 PASS
Distilled the Stage-1 optimistic teacher into a fast reactive policy MLP π(a | LEARNED slot-state[raw4+heading] +
prev-action) — reads the learned representation, NO per-step rollout. Pure BC FAILED (0/24, fires 0% — rare-critical
FIRE class ignored by CE + BC distribution shift). FIX = FIRE-upweighting + 3 DAgger iters (re-label the policy's OWN
states with the teacher): FIRE share 0→12%, wins 0→12. **GATE 2: learned policy WON 12/24 (50%), fires 12%, got-hit
6** — ≫ random 2/12 + vmpc 0/12, retains ~⅔ of teacher's 9/12, vs ceiling 10/12. ⇒ genuine deployable "the model
plays": learned perception → learned reactive policy → wins half its games vs the engaged enemy, WITHOUT closing the
rollout-precision limit. `combat_policy.pt`.
### FULL ARC: Stage1 (controller was the wall — optimistic closed-loop ~9/12 on the imprecise setting, vmpc 0) →
Stage2 (a LEARNED policy realizes it deployably — 6/12) = Part III "the model plans and plays", achieved without
closing the precision limit.
## Step 4 — Combat raw k-window — PENDING
## Step 5 — Combat rollout-augmented (the occurrent test) — PENDING

## Invariants (to confirm once V is built)
stop-gradient ON THE TARGET · loss = BCE · window used consistently both sides of TD · on-policy evaluation.
V = P(win | s, π_data) — policy-dependent. Swing = informativeness, NOT causal necessity (do(¬m) = next rung).
