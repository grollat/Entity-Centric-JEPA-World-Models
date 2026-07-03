# Seed-robustness experiment — perception across both games

Decision experiment (prereq for Phase 3). Measures how much each candidate front-end recovers the
**slow/still-entity** localization the motion-only seed (C0) fails, stratified by TRUE entity speed,
on BOTH games. Pixels-only perception; true state EVAL-ONLY (speed bins + scoring). Same code both games.

## Candidates (biology → mechanism)
- **C0** motion salience (magnocellular / frog) — current seed.
- **C1** structural confidence (parvocellular / sustained) — Transporter heatmap peak concentration; motion-free.
- **C2** self-motion coherence (microsaccade) — jitter the read-frame, rank by tracking of the induced shift.
- **C3** hybrid — union of normalized C0∪C1∪C2.
- shared **dedup** (cheap-test finding): merge co-located keypoints + drop effector-duplicates, else a
  double-detected fast entity starves a slow one.

## Headline — median px error by entity × speed-bin × candidate
(global single kp→true calibration → a ~5px floor on well-localized entities; the COMPARISON is the
signal, not the absolute floor. A catastrophic value = the entity's channel was not selected.)

### breakout
| entity / speed | C0 | C1 | C2 | C3 |
|---|---|---|---|---|
| ball stationary | 4.8 | 4.8 | 4.8 | 4.8 |
| ball slow | 4.1 | 4.1 | 4.1 | 4.1 |
| ball medium | 3.8 | 3.8 | 3.8 | 3.8 |
| ball fast | nan | nan | nan | nan |
| paddle stationary | 1.7 | 1.7 | 1.7 | 1.7 |
| paddle slow | nan | nan | nan | nan |
| paddle medium | 1.7 | 1.7 | 1.7 | 1.7 |
| paddle fast | nan | nan | nan | nan |

### pong
| entity / speed | C0 | C1 | C2 | C3 |
|---|---|---|---|---|
| ball stationary | 17.0 | 17.0 | 8.5 | 17.0 |
| ball slow | 11.3 | 7.9 | 7.9 | 8.4 |
| ball medium | 52.1 | 10.3 | 9.0 | 11.0 |
| ball fast | nan | nan | nan | nan |
| paddle stationary | 11.0 | 7.7 | 7.7 | 7.7 |
| paddle slow | nan | nan | nan | nan |
| paddle medium | 13.5 | 7.7 | 7.7 | 8.8 |
| paddle fast | nan | nan | nan | nan |
| opponent stationary | 94.0 | 6.0 | 5.1 | 6.9 |
| opponent slow | 124.0 | 5.4 | 4.2 | 6.9 |
| opponent medium | nan | nan | nan | nan |
| opponent fast | nan | nan | nan | nan |

## Cost (sec/episode)
| game | C0 | C1 | C2 | C3 |
|---|---|---|---|---|
| breakout | 0.08 | 0.12 | 0.28 | 0.34 |
| pong | 0.06 | 0.11 | 0.28 | 0.34 |

## Verdict (pre-registered criterion: slow-bin recovery · no ball regression · game-general · cheapest)
- **C0 fails the slow/still entity**: Pong opponent stationary/slow ≈ 94/124px — the motion-only seed
  does not select a near-stationary entity (the frog-can't-see-the-still-fly bug), reproduced quantitatively.
- **C1, C2, C3 all recover it** to ~4–7px (the calibration floor) — the slow entity is now selected.
- **No ball regression**: the structural candidates do NOT hurt the fast/bouncing ball (C0 is in fact
  worse on the ball too, from its messy selection); guard PASSES.
- **C2 best on the opponent** (≈4–5px) but ~5× C0's cost (jitter probes); **C1 nearly as good** (≈5–6px)
  at ~2× cost; **C3 (hybrid) does not beat C1/C2 alone** — the union dilutes.
- **Breakout**: all candidates equal (~4px ball / 1.7px paddle) — the 2-entity case was never the gap.

## Recommendation matrix (grollat decides)
| criterion | C0 | C1 | C2 | C3 |
|---|---|---|---|---|
| recovers slow entity (perception) | ✗ (94px) | ✓ (~5px) | ✓ best (~4px) | ✓ |
| opponent SEPARATION gap (decorrelated — the real binding test) | **−0.849** | **+0.760** | **+0.790** | – |
| no ball regression | – | ✓ | ✓ | ✓ |
| game-general (same code) | ✓ | ✓ | ✓ | ✓ |
| cost | cheapest | **2×** | 5× | 6× |
| → | the bug | **best value** | best accuracy | redundant |

**Reading**: both C1 and C2 achieve clean slow-entity SEPARATION (gap +0.76 / +0.79, decorrelated) — they
differ only in COST, which is **platform-dependent**, so the perception channel is a **deployment config**
(`SEED_MODE` env / `SeedCandidates(mode=…)`), not a baked-in choice:
- **C1 (structural/parvocellular)** — DEFAULT for software/sim: ~2× cost, no extra sensor reads.
- **C2 (self-motion/microsaccade)** — for a ROBOTIC vision system that already jitters its sensor in
  HARDWARE, the read-frame-jitter probes are FREE, so C2's ~5× *software* cost vanishes and its marginally
  better separation makes it the pick. Set `SEED_MODE=C2` on such a platform.
- C3 redundant; C0 is the original bug (kept for ablation).

## Stage 2 — downstream propagation

> ⚠️ **CORRECTION (the diagonal-only G-bind below is CONFOUNDED).** The Pong opponent *tracks the ball*
> (measured ball_y↔opp_y correlation **+1.00** in tracking play), so opponent-position ≈ ball-position and a
> high diagonal R² (opponent-slot→opponent) does NOT prove the opponent is bound to its OWN slot vs entangled
> with the ball — binding ≠ position-decodability (lessons #1/#9). The honest test is the OFF-DIAGONAL on
> DECORRELATED (random-opponent) data — see the next section. **Do not read the 0.998 below as "binding".**

| candidate | opponent G-bind R² (diagonal — CONFOUNDED) | opponent G-pred predictor vs CV (slot-L2) |
|---|---|---|
| C0 motion | 0.750 | 0.023 vs 0.031 |
| C1 structural | 0.998 | 0.040 vs 0.017 |
| C2 self-motion | 0.999 | 0.011 vs 0.009 |

- The diagonal SUGGESTS propagation (0.750→0.998) but cannot distinguish binding from the opponent-tracks-ball
  confound. The decorrelation check (below) is what decides it.
- **G-pred is NOT a clean cross-seed discriminator (honest catch)**: C0's predictor "beats CV" only because
  its NOISY seed makes CV noisy too; a clean C1/C2 opponent slot makes CV a strong baseline the 2000-step
  predictor doesn't clear. CV-quality tracks seed-quality, so predictor-vs-CV cannot rank seeds. (Also C1-vs-C2
  absolute slot-L2 isn't comparable — C2's slots are lower-norm; the within-candidate ratio puts C2 nearer
  parity, 1.2× vs C1 2.4×.) Undertraining, not a candidate failure. → **G-bind is the decision axis.**
- **C1 ≈ C2 on the (confounded) diagonal.** Real binding decided below.

## Stage 2b — binding SEPARATION on DECORRELATED data (the honest test)
Full slot×entity R² on random-opponent eval (ball_y↔opp_y corr ≈ 0); SPECIALIZATION GAP = diagonal − max
off-diagonal. Positive gap = the slot decodes its OWN entity and not the others (genuine separation).

**Cheap precursor — existing model (EntitySeed ≈ C0):**
- TRACKING data (corr +1.00): opponent diag 0.996 / off-diag 0.998 → gap **+0.002** (vacuous — everything
  decodes everything).
- DECORRELATED data (corr −0.01): opponent diag **0.079** / off-diag **0.978** → gap **−0.899**. The
  "opponent slot" decodes the BALL, not the opponent. **The opponent is NOT bound** — it is a 2nd ball
  tracker. (paddle gap +0.707, ball +0.320 — both genuinely bound; only the ball-tracking opponent is lost.)
- ⇒ the Stage-2 "0.998 opponent binding" was ENTIRELY the opponent-tracks-ball confound, as suspected.

**Candidate check (retrained C0/C1/C2, 2000 steps, decorrelated eval, each with its own seed):**
| candidate | opponent diag | opponent off-diag | opponent SPECIALIZATION GAP | verdict |
|---|---|---|---|---|
| C0 motion | 0.129 | 0.978 | **−0.849** | opponent slot = ball tracker → NOT bound |
| C1 structural | 0.956 | 0.196 | **+0.760** | cleanly SEPARATED |
| C2 self-motion | 0.984 | 0.194 | **+0.790** | cleanly SEPARATED |

(ball gap ~+0.33, paddle ~+0.70 for all three — always bound; only the ball-tracking opponent was at risk.)

**Verdict = the GREEN branch.** C0's diagonal-only "binding" was the opponent-tracks-ball confound (on
decorrelated data the opponent slot decodes the BALL at 0.978, the opponent at 0.13). C1/C2's CORRECT opponent
seed — anchoring the slot at the opponent's distinct location, where `bind_cond` reads its local features —
produces GENUINE SEPARATION: the opponent slot decodes the opponent (0.956/0.984) and not the ball
(~0.195), even decorrelated. So the seed fix buys **separation, not just localization** — the perception gain
really propagates to binding. (Note: this also means binding-separation did NOT require decorrelated *training*
— the conditional seed alone suffices here, because the slot is anchored at the entity's own location.)

## Institutionalized (so the confound can't recur silently)
The decorrelated off-diagonal is now a STANDARD gate, not a one-off: `portability/separation_gate.py` (game-
general — each game declares an eval-only decorrelation config; `DECORRELATED_FACTORY`) is called by `g_bind`
as section **[2] SEPARATION GATE**, the AUTHORITATIVE binding status (the diagonal [1] is labeled confound-
prone). G-bind on the adopted C2 model now reports: ball gap +0.81 / paddle +0.77 / opponent +0.71 → GATE
PASS. Any future game with correlated entities (escorts, formations, shooter+bullets) runs the same gate and
cannot post a confounded diagonal. Folds into the BFO continuant/separation probe by the same call.
**Base seed = C2** (marginally best separation; cost-free on robotic-vision HW). C1 is the software fallback.

## Caveats / open
- Random-opponent eval is out-of-distribution for the predictor (trained on tracking), but the binding
  readout is per-frame (reads local features at the seeded position), so the SEPARATION metric is valid.
- Global single-affine calibration inflates absolute well-localized errors (~5px floor); the C0-vs-rest
  comparison and the speed-stratification are unaffected. A per-entity calibration would tighten the
  floor but reintroduces the opponent-tracks-ball confound, so it is deliberately NOT used.
- Stage-2 G-pred used short 2000-step retrains; given the CV-tracks-seed confound it is not the decision
  axis (G-bind is). `seed_robustness/downstream.json`.

## Artifacts
`portability/seed_candidates.py` (C0–C3 + dedup) · `seed_robustness/run_candidates.py` ·
`stratified_eval.npz` · `curves_{breakout,pong}.pdf` · this report.

**Status**: Stage 1 (perception) + Stage 2 (downstream) + Stage 2b (decorrelated binding-SEPARATION) complete.
The decorrelation control (added after the confound was caught) confirms C1/C2 achieve genuine opponent
SEPARATION (gap +0.76/+0.79) where C0 fails (−0.85). Recommendation = **C1** (separation tied with C2 within
noise, at 2× vs 5× cost). The binding question is now answered with the control in place → ready for the C1-vs-C2
confirm + Phase 3 green-light.
## COMBAT (Phase 3) — binding measured on the 11px seed BEFORE the recipe
Decisive cheap gate (per spec): train the Combat CORE (binder+predictor) on the unchanged C2 seed, then the
DECORRELATED separation gate. NOT the recipe. n_dynamic=2 (tanks), num_actions=6, transporter_combat (K=8).

**Result: GATE FAIL — seed-limited.** On decorrelated play (independent enemy; enemy↔player corr 0.28):
- slot×tank R²: diag tank 0.434 / opponent 0.330; the "tank" slot decodes the OPPONENT (0.524) better than the
  tank (0.434). gaps: tank −0.090, opponent +0.137 → BOTH **ENTANGLED** (and the diagonals are themselves low,
  i.e. binding fails outright, not just leaks). identity-swap rate 9.7%.
- **seed error is size-relative and over budget**: tank 16.6px = **1.38× tank-extent = 2.08× conv-patch**;
  opponent 38.2px = **3.18× extent = 4.77× conv-patch**. Seed error > conv-patch (8px) ⇒ the binder reads the
  wrong location ⇒ binding can't work. (`results/combat_gbind.npz`.)

**Decision (pre-committed):** binding is seed-limited → tighten the seed, GAME-AGNOSTIC ONLY, then re-run this
gate. The tightening becomes the result. Do NOT build the recipe on this seed.

### Three cross-game localizations banked here (the ladder working, not Combat quirks)
1. **Seed budget is ENTITY-SIZE-RELATIVE.** Report seed err / conv-patch (~8px), not raw px. Combat fails
   because 16–38px > 1× patch even though 11px "sounds fine" for a 12–20px tank. Fold this relative metric
   into the seed-robustness gate so future games are judged on the relative budget.
2. **Agency = action→displacement is too narrow for ROTATING agents.** Combat's ⅔-turn actions dropped
   effector-detection to 81% (vs Pong 100%); the general form is action→**pose** change. This exposes that the
   representation carries **no orientation** — a representation gap, not a Combat quirk.
3. **The Transporter tracks PARTS, not objects.** The keypoint chases the rotating barrel (→ the 11–38px
   offset). Game-agnostic fixes: fewer-K (force whole-object coverage) or a segmentation front-end. A
   cross-game perception finding.

### Stage 1 — game-agnostic seed-tightening: ALL LEVERS INSUFFICIENT → STOP for review
Pre-committed plan: tighten the seed with game-general levers only, re-gate, and proceed to the recipe **only**
if seed err / conv-patch < 1 for BOTH tanks. Tested three levers on the improved harness (seed-selection +
per-episode latched channels + slot↔tank Hungarian match — less pessimistic than the per-channel eval that gave
16.6/38.2px above). Baseline (raw keypoint) is already the best localization; the budget is **8px (1× patch)**:

| lever | tank | opponent | effector-hit | slot↔tank swap |
|---|---|---|---|---|
| raw (none) | 10.0px **1.25×** | 13.7px **1.72×** | 56% | 53% |
| centroid (intensity-blob) | 11.6px 1.45× | 14.8px 1.86× | 62% | 40% |
| EMA (temporal smoothing) | 10.3px 1.29× | 13.1px 1.64× | 56% | 53% |

(`results/combat_gbind_fixed.npz`.) **No lever brings either tank under 1× patch; centroid makes localization
*worse*.** Diagnosis — the refinements target part→object offset, but that is **not** the bottleneck:
- **Centroid is contaminated by the maze.** Walls (large pixel mass) sit inside the refinement window and pull
  the intensity-weighted centroid off the hull. The no-pixel-value-constant rule forbids thresholding them out,
  so the centroid cannot isolate the tank blob in a cluttered field. (Pong/Breakout/scales have no clutter →
  this lever would work there; it is specifically defeated by Combat's maze.)
- **EMA is flat.** The barrel-offset oscillation it would average out is a minor error component; when a tank
  drives straight the offset is *constant* (not oscillating) so EMA can't remove it, and it only adds lag.
- **The real bottleneck is two things a local keypoint refinement cannot fix:** (a) the *raw* keypoint is already
  10–14px for a 5px tank — coarse Transporter localization against maze clutter; (b) identity is unstable —
  effector-detector hits the player only ~56% and slot↔tank swaps ~50% (two identical tanks confuse a per-channel
  point detector). Refinement operates per-keypoint and addresses neither.

**Pre-committed decision honored: do NOT force the recipe.** The spatial-softmax/clustering family of fixes is
insufficient for Combat; the next lever is a **segmentation-lite front-end** (whole-object support so localization
and identity stop depending on a single salient point), which is a larger change than a seed refinement. Combat
recipe stays GATED. Phases 1 & 2 (Breakout, Pong) remain CLOSED and unaffected — `refine` defaults to `None`, so
no other game's path changed. **Stopping here for review per the spec.**

### Rotation probe — does curl-of-local-flow recover per-entity angular velocity at object scale? (MEASURE ONLY)
The effector floor (~56%) is because agency is probed by action→**displacement**, but a tank mostly **rotates in
place** (net translation ≈ 0). A rotating rigid body produces a flow field that is near-pure **curl** localized to
its body (the gun barrel sweeps tangentially) — the MST/MSTd reading of the Koenderink first-order flow
decomposition. Cheap precheck before any architecture change: dense Farnebäck flow (pixel space) over a body-sized
window, decomposed into curl / divergence / mean-translation, scored against the sim's TRUE angular velocity
(eval-only target — orientation never fed in). Ablated over render scale (84² anisotropic model input, iso 6px,
iso 12px) × temporal window (1/2/4 frames). (`results/combat_rotation_probe.npz`.)

**Verdict: QUALIFIED PASS — rotation DIRECTION is recoverable and rescues agency; rotation MAGNITUDE is weak.**
- **Sign / direction (clean pass):** curl sign-accuracy 76–88% both tanks (chance 50%), best with a longer temporal
  window; **82%/79% at the model's actual 5px anisotropic input** (model84 w4). Direction is robustly readable at
  object scale.
- **Translation control (the decisive confound — passes for the player):** on purely-translating frames curl
  collapses (iso120 w4: 0.005 vs 0.024 rotating, ~5× margin) ⇒ curl is **not** a motion-magnitude detector.
  Margin is tighter for the opponent (~1.8×), which roams with translation+rotation entangled. Stationary curl =
  0.000 (noise floor).
- **Magnitude (weak, SNR-limited):** single-frame |curl|~|ω| correlation ≈ 0; a 4-frame window lifts it to
  r≈0.25–0.36 (tank) but only 0.05–0.15 (opponent). Signal is present at 5px but per-step flow is too noisy for
  precise magnitude — a motion-field **SNR** limit (mitigated by temporal integration), not a hard resolution
  floor. Object-scale samples: 100 (84²) / 208 / 530.
- **Decomposition caveat:** divergence (~0.01–0.017) is comparable to curl magnitude — the full first-order
  decomposition is **not** clean at object scale; only the curl-**sign** channel is reliable.
- **Agency preview (the point):** action→**CURL** R² = **0.125** vs action→**DISPLACEMENT** R² = **0.002** (player,
  model scale). Displacement is essentially unpredictable from action (rotate-in-place ⇒ the 56% floor); curl is
  ~60× more action-predictable ⇒ re-posing agency as action→(translation, curl) would lift the effector off the
  floor. This is the generic, game-agnostic **pose-CHANGE** channel (any rigid rotator, any game; curl operator,
  no tank template, no pixel-value masking).

**Next (separate run, gated on this PASS):** add the per-entity curl channel and re-pose agency as
action→(translation, curl). This is the first of the three Combat fixes (rotation); it does **not** by itself fix
localization/identity (still seed-limited per above) — the segmentation-lite front-end remains the open lever.

### Agency on first-order flow — action→displacement → action→(translation, curl) (PROBING)
Banked the rotation fix: the effector detector now reads the full first-order flow. `effector_by_flow` (in the
shared `SeedCandidates`, reusable by every game verbatim) scores each channel by action→(translation, curl) and
takes the argmax — a **strict generalization** of action→displacement (translation block = old detector verbatim;
curl block only ADDS; a zero-variance guard makes static channels contribute 0 so it reduces exactly to the old
detector when ω≈0). Curl is per-step (aligned to the single action that caused it), used as an agency
**sign/presence** signal only — magnitude is NOT wired anywhere (SNR-deferred). (`results/combat_agency_flow.npz`.)

**Verdict: QUALIFIED PASS — no-regression solid; Combat lift real on average but seed-noisy, localization-gated.**
- **No-regression (solid):** Pong & Breakout paddle-hit stay **100%** (translation-only, ω≈0) — the curl term
  never degrades the games where displacement already sufficed. (Found+fixed two harness confounds en route, both
  game-general: a zero-variance flow channel scored a spurious R²=1.0 until the constant-target guard; and a
  ball-tracking / unlaunched-ball policy made non-effectors action-correlated — decorrelated, ball launched.)
- **Combat (real but not yet solid):** pooled over 8 seeds / 128 decorrelated episodes, effector-hit **66%±15%
  (action→flow) vs 54%±14% (action→displacement)**, +12% average over displacement and above the ~56% floor —
  but **seed-noisy** (flow beats displacement in only 62% of seeds; per-seed 44–88%). Two-tank separation gap
  median +0.014, 69% of episodes positive (positive but modest). On a rotate-in-place tank displacement R² is
  ~0.005 (≈0, the cause of the floor); curl R² ~0.042 carries what agency is recovered.
- **The bottleneck is localization, not the concept.** The probe's TRUE-centred action→curl R²=0.125 falls to
  ~0.042 read at the seed-limited keypoint (10–14px error). An R-sweep of the curl window (7→20px) did NOT help —
  a wider window dilutes the rotation curl with static background + the other tank (wcurl halves), so agency
  can't be decoupled from localization by widening. Curl-agency works where the keypoint is decent and degrades
  where it isn't.
- **Decision (pre-committed FAIL-branch honored):** effector ID is improved but **not solid** ⇒ do **NOT** advance
  to any predictor pose-state; curl magnitude stays deferred. The agency *mechanism* (action→first-order-flow) is
  banked and general; its Combat payoff is gated by the same unsolved localization → **segmentation-lite remains
  the master lever**. Three Combat blockers, one root cause.

### Segmentation-lite STAGE 0 — motion-coherence localization precheck: PASS (build Stage 1)
The master lever. Both appearance fixes are refuted (intensity-centroid poisoned by static walls 1.25–1.86×;
window-widening dilutes). Motion coherence (common-fate grouping — cluster pixels that move together) dodges
clutter because static walls don't move and drop out of the moving mask. Stage 0 measures ONLY whether it can
localize under budget before building anything: dense flow → moving mask (adaptive motion floor, not a pixel-value
constant) → connected components → motion-weighted centroid. (`results/combat_segmentation_precheck.npz`.)

**Verdict: PASS — motion-grouping clears the clutter for moving tanks.**
- **Localization (the gate):** moving **tank 3.7px = 0.47× patch**, **opponent 3.4px = 0.43× patch** (raw and
  affine-calibrated agree) — well under the 1× budget that centroid/keypoint missed (~3× better). Decisive.
- **Standstill control:** a stopped tank is lost 59% (tank) / 44% (opponent) of still-frames — motion grouping
  loses a stationary object, as expected. Sizes the **persistence** requirement (not a fail).
- **Crossing control:** 68% of close encounters (tanks within 1.5× patch) merge into one blob — the
  **correspondence** stress case Stage 1's tracker must split.
- **Pre-committed decision honored:** under budget → **BUILD Stage 1** (motion-coherence localizer + persistence
  memory for stopped objects). The convergence test (does fixing localization lift binding/identity/agency
  together?) follows.

### Segmentation-lite STAGE 1 — convergence test: the one-root-cause model is PARTIALLY REFUTED
Built the motion-coherence seed + a persistence tracker (`motion_seed.py`) and ran the cheap convergence metrics
(localization / identity / agency) + the required Pong/Breakout no-regression, gating the expensive binder retrain.
(`results/combat_segmentation_gates.npz`; oracle diagnostics inline.) The spec's instruction: "if localization
improves but the three do not follow, the model is wrong — say so." **It does not fully follow — saying so.**
- **Localizer works (movers): confirmed.** Oracle per-frame motion-centroid localizes the moving player at
  **3.0px = 0.38× patch** (matches Stage 0), vs the 1.25× raw-keypoint baseline. Motion coherence genuinely
  clears the clutter for a moving object.
- **Identity/swap: lifts (the one that follows).** Slot↔tank swap **53% → 20%** with motion-seed + persistence.
- **Agency: REFUTED as localization-bottlenecked.** Even with the centroid *on* the moving tank, action→curl
  R²=**0.024** — no better than the bad-keypoint 0.042. The true-centred ceiling over 8 seeds is only **0.082**
  (the single-base-900 0.125 was optimistic), and localization quality and action→curl are **decoupled** (0.38×
  centroid → 0.024 vs 1.25× keypoint → 0.042). Agency's bottleneck is **motion-field SNR at 5px**, a SEPARATE
  limit from localization — fixing localization does not fix it.
- **No-regression: FAILS at the localizer level (not just the tracker).** Motion-coherence regresses the CLOSED
  games' still/slow entities — Pong paddle 2.9px / opponent 4.2px (oracle) where the appearance Transporter is
  **sub-pixel** (0.2 / 0.1). Motion cannot localize a still object; motion and appearance are **complementary**
  (magno/parvo), so a deployable front-end must **FUSE** them, not replace the appearance detector.
- **Tracker:** my first-cut persistence tracker further degrades moving localization (3.0px oracle → 11.8px
  tracked) — real multi-object-tracking work, but moot given agency + no-regression already fail at the concept
  level.

**Verdict & decision:** cheap-convergence gate fails (agency↑ N, no-regression N) ⇒ **do NOT retrain the binder.**
Combat's blockers do **not** share a single root cause that one fix dissolves: localization-fixing helps identity
(and would likely help binding), but **agency is independently SNR-limited at 5px**, and **motion-localization is
not a drop-in replacement** (regresses still objects → needs fusion + a real tracker). Motion-coherence is banked
as a **clutter-immune localizer for MOVERS, complementary to appearance detection** — not a master lever that
lifts everything. **Recommendation:** stop compounding Combat's stacked blockers (clutter-localization +
still-object + rotation-SNR + tracking); take **Space Invaders** as the cleaner path to the N=3 generalization
result — larger sprites, no rotation, an appearance detector that already works. (The spec's stated alternative.)

### Combat BUILD-1 — fused localizer + real tracker → binding milestone: LOCALIZATION solved, IDENTITY is the residual (gate FAIL)
Built the integrated front-end (`fused_seed.py`): a motion⊕appearance localizer fused per-track by CHANNEL
CONSISTENCY (trust the appearance keypoint where it agrees with the track's constant-velocity prediction — clean
scenes → sub-pixel; clutter → barrel/wall keypoints are off-prediction and rejected → fall back to the
clutter-immune motion centroid; consistency gate scales with speed, Mahalanobis-like) + a multi-object tracker
(CV prediction, gated Hungarian association, spawn/kill = variable count, coast-persistence). Cheap prechecks
gated the retrain. (`results/combat_fused_localizer.npz`, `results/combat_gbind_fused.npz`.)

**Prechecks — localization & no-regression PASS, identity-stability FAILS:**
- **Localization (per-frame): SOLVED.** Combat tank 0.37× moving / 0.39× still, opponent 0.48× / 0.63× patch —
  both movers AND stopped tanks under the 1× budget (vs 1.25/1.72× baseline). track-err 11.8→**3.5px**.
- **No-regression: still/slow PASS, one caveat.** The consistency fusion (which replaced a motion-ENERGY
  selector that wrongly routed clean-game movers — measured) + a velocity-scaled gate restore Pong paddle
  **0.2px**, opponent 0.4px, Breakout paddle 0.2px / ball 1.5px — the still/slow entities motion-only had
  regressed are back to baseline. Caveat (documented): Pong's fast ball 3.8px vs 1.7px — a correlated-entity
  correspondence artifact (the opponent *tracks* the ball; ball on its dedicated track only 53%), on a CLOSED
  game that keeps its Transporter seed anyway.
- **Identity / stable seed: FAILS — the residual.** The binder consumes `seed_positions` (two STABLE per-episode
  slot trajectories), not per-frame detections. Across 8 episodes only **2/8** have both tank slots < 1× patch;
  in the rest a slot lands **40–66px** off. Cause: two IDENTICAL tanks that cross + clutter spawning spurious
  "mover" tracks + track death/respawn → fixed-slot identity churns. swap-through-crossing improved 53→35% but
  is not solved.

**Milestone gate — FAIL (ENTANGLED), as predicted by the seed instability.** Retrained the binder on the
fused+tracked seed (2000 steps, no scale-collapse, architecture FROZEN) and ran the decorrelated separation gate:
tank diag 0.524 gap **+0.128**, opponent diag 0.486 gap **−0.089** → BOTH **ENTANGLED** (the tank-slot decodes
the opponent as well as the tank); seed err 64.7/93.1px (the unstable `seed_positions`, dominated by the bad
episodes). identity-swap 1.1% (slots frozen — stable but wrongly placed).

**Verdict (pre-registered FAIL-branch, named not papered over):** localization is fine; **binding still fails
because the residual is the TRACKER's per-episode IDENTITY of identical objects** (correspondence through
crossings), a separate hard problem (robust multi-object tracking / appearance re-ID of indistinguishable
targets) that four principled tracker fixes did not close. Combat's identity blocker is the irreducible core —
two identical tanks have no appearance cue to tell them apart, and motion/velocity continuity alone breaks at
crossings. **Recommendation stands and is now strongly evidenced: Space Invaders for the N=3 result** — its
entities are visually distinct and don't cross-and-swap, so identity is trivial and the appearance detector
already localizes them; Combat's identical-object identity is a research problem to revisit deliberately, not a
blocker to grind through for the generalization headline.

### Combat ROTATION-OBSERVABILITY precheck — VERDICT (i): Δθ recoverable → identity is ARCHITECTURE, not sensor (revives Combat)
Full report: `COMBAT_ROTATION_OBSERVABILITY_REPORT.md`. The identity blocker (two identical tanks) needs an
agency cue, and the in-thesis cue is "the player is the tank whose motion tracks the actions" — but most Combat
actions ROTATE in place, which a position/flow front-end discards. Measured (game-general shape-moments, eval-only
truth) whether orientation is readable at sprite scale: **YES for Δθ.** A 5px tank is anisotropic (86% frames
e>1.3); **Δθ↔rotate-action correlation +0.55 at the 84-input, +0.67 at hi-res**; separation gap (true vs shuffled
action) **+0.49 / +0.67**. Three constraints: it's Δθ not absolute heading (clutter-robust by differencing); read
from PIXELS (φ1 conv features are DEAD for orientation, +0.04); a finer sensor ~doubles the gap. **This overturns
the earlier flow-curl agency negative — that was the wrong estimator (curl 0.082 vs moments-Δθ 0.55), not
unobservable rotation.** ⇒ Combat's identity blocker is an ARCHITECTURE problem (we discarded rotation), not a
sensor wall. Greenlight an orientation-based agency-identity build (per-track Δθ↔action descriptor) — the next
build, gated on this verdict; crossing-survival is its decisive test.

### Combat BUILD-2 STAGE-0 gate — Δθ↔action under MIXED play: holds ONLY with FOVEATION (architecture decision)
Before building the crossing mechanism, gated on whether the Δθ↔action descriptor survives MIXED
translation+rotation play (the precheck's +0.55 was solo rotation-in-place, where the window is stationary and
static walls cancel in Δθ). (`results/combat_orientation_agency.npz`.) Result — the in-thesis "5px suffices"
claim does NOT survive translation:
- **Fixed window FAILS** (+0.21): when the tank translates, the moving window slides over changing maze walls (a
  wall cell ≫ the 5px tank in mass) → the moments axis tracks wall-turnover, not tank rotation (rotate |Δθ|
  collapses 8.9°→1.2°/frame). The spec's named fix (centroid-register) is WORSE (+0.02 — walls dominate the
  centroid too).
- **Motion-mask read RECOVERS it** (+0.64) — isolate the tank from static walls via its motion (game-general),
  then moments on the masked blob — BUT only at a **foveated finer source** (hi-res 12px; rotate 13.2° ≫
  control 1.4°). At the **native 5px input it FAILS** (+0.36, rotate 15.5° ≈ translation-control 15.6° → no
  separation; the masked bbox is too small at 5px).
- **Verdict (pre-committed: localize & stop, do NOT build the crossing on a rotation-in-place-only descriptor):**
  build-2 is VIABLE but requires a **foveated translation-robust orientation channel** (motion-mask + a
  finer-than-5px patch per tracked object). This is an **architecture decision** — foveation is a standard
  active-vision primitive (analogous to the C2 microsaccade the project already adopted for robotic-vision HW),
  game-general (foveate any tracked object, any game), pixels-only, and a channel parallel to the binder's 84-input
  conv stack (which is unchanged). If foveation is acceptable → build the crossing mechanism on the foveated read;
  if the claim must stand at native 5px → orientation-agency identity is not viable for Combat and Space Invaders
  remains the clean N=3 path. STOPPED for this decision; crossing mechanism NOT built.

### Combat BUILD-2 STAGE-0b — foveation sweep (resolution × estimator): minimum viable = 2× (moments)
Quantified the foveation commitment before adopting it (`COMBAT_FOVEATION_SWEEP_REPORT.md`,
`results/combat_foveation_sweep.npz`). Motion-masked, realistic mixed play, 3 estimators × 5 resolutions:
- **No estimator clears native 5px** (all dead, rotation Δθ ≈ translation jitter) → foveation is required.
- **moments wins; barrel-vector is dead at every resolution** (large Δθ but equally large translation noise → no
  separation) — answers the open "does directional-extremum beat the covariance axis at low res?" with NO.
- **Minimum viable = 2× (~10px), moments:** corr +0.55, rotation 11.5° ≫ control 2.0° (~6× separation); 2.5×/3×
  don't improve (knee at 2×). A MODEST commitment, not the ≥3× "below the floor" regime.
- **Decision (the user's, sensor-model commitment):** adopt 2× foveation (active-vision rung — like the adopted C2
  microsaccade; separate channel, 84×84 binder untouched) → build Stage-1 crossing mechanism + decisive
  crossing/separation gate; OR decline → deeper action-history→trajectory-predictability agency route, or Space
  Invaders for N=3. STOPPED for the go/no-go.

### Combat BUILD-2 STAGE-1 — orientation-agency identity through crossings: FAILS decisive test (observability ≠ identity)
Adopted 2× foveation (decision A) and built the full mechanism: build-1 tracker → per-slot 2× foveated
motion-masked moments-Δθ → trailing-window (N15) Δθ↔action descriptor → player-anchored slot ordering (hysteresis),
re-assigning identity at crossing-exit. Decisive test = re-assignment accuracy at REAL two-tank crossing-exits, as
a function of recovery time, per-crossing distribution. (`results/combat_orientation_agency.npz`.)
- **Decorrelated enemy (32 crossings):** orientation **66% peak** vs build-1 baseline 56% (chance 50%) — a
  consistent ~+10pt edge at every recovery delay, but **below the 75% bar**, and it *degrades* with recovery time
  (66%→34%). Player slot localizes well (0.68× patch) and the label is stable (swap 1.9%) → the descriptor picks a
  **stable but only-66%-correct** player. Longer descriptor windows make it WORSE (N40 56%, N80 53% — a long window
  averages over track-swaps), so the lever is exhausted.
- **Tracking enemy (20 crossings):** ~chance (40–67%, noisy) — the enemy's ball-/player-correlated rotation
  confounds the descriptor, exactly the anticipated Pong opponent-tracking confound.
- **Binder NOT retrained** (gate: re-assignment below bar — don't run the separation gate on a descriptor that
  can't anchor identity).

**Verdict & residual (named):** orientation OBSERVABILITY (Stage-0: Δθ↔action +0.55 with 2× foveation) does **not**
translate into reliable crossing IDENTITY (~66% peak). The gap is crossing-scale: per crossing, the tracked-slot
Δθ↔action evidence is too weak to cleanly separate player from enemy (corr 0.55 ⇒ ~70% separability ceiling, eroded
by tracker noise at the merge + sparse rotation actions in roam play), and a tracking enemy erases it. **This is the
THIRD independent confirmation** (build-1 tracker swap 35%; build-2 orientation 66%) that Combat's **identical-object
identity through crossings is the irreducible blocker** — not localization (solved), not rotation observability
(solved), but turning a weak per-crossing agency cue into reliable re-ID of indistinguishable targets.
**Recommendation (now overwhelmingly evidenced): Space Invaders for the N=3 generalization result** (distinct,
non-crossing entities → identity trivial, appearance detector works); Combat identical-object identity = a research
problem (needs a fundamentally stronger re-ID signal, e.g. learned appearance embeddings — out of the current thesis
scope), revisited deliberately, not ground through for the headline.

### Combat SWAP-COST — does identity-swap actually cost the world model? REDUNDANCY is the in-thesis solve
Reframed the blocker: build-2 judged re-ID by accuracy (66%<75%), but the consumer is the ROLLOUT, not the label.
Measured what a swap costs scene prediction (`results/combat_swap_cost.npz`, predictor = `entity_jepa_combat.pt`,
oracle identity eval-only).
- **Architectural fact (decisive): scene prediction is EXACTLY permutation-equivariant.** The RelationalPredictor
  is attention-based (perm-equivariant by construction) and injects the action at ONE slot (`add[:,effector_slot]`);
  the empirical perm-equivariance residual is **0.0000**. So swapping the two tank labels yields the SAME predicted
  scene — identity-swap costs **zero** for scene prediction by construction; the ONLY possible cost is action→slot
  routing.
- **Swap-cost rollout: gap ≈ 0 at every horizon** (1→8 steps; tank GAP +0.0, opponent +0.1px) — a swap does not
  degrade the scene rollout. **Recovery:** error after a swap window grows only as the normal horizon curve (no
  persistent penalty). Rotation actions mis-route ~free (in-place → no position effect).
- **HONEST CAVEAT (control run):** this predictor UNDER-USES the action — on translation frames (true displacement
  1.85px/f) the player 1-step error is **1.83px under both true-action and NOOP** (action inert). Cause: it was
  trained on the C2 seed where the effector slot was correct only ~56%, so the action was an unreliable signal →
  the model learned to ignore it. So the empirical action-routing cost is ~0 partly because the action is inert
  here — NOT a clean measurement of a good predictor's routing cost. But the action-routing cost is bounded and
  small regardless: it is the action's POSITION effect (rotation in-place ≈0; translation ≈2px/step, transient,
  recovers on separation), and the architecture guarantees it is the only swap cost.
- **Verdict & decision (pre-registered): swap cost small + transient + recoverable + concentrated in
  action-routing ⇒ identity-swap does NOT prevent scene prediction ⇒ the in-thesis solve is REDUNDANCY** (soft
  probabilistic identity P(slot=player), no hard commit; action routed by the belief; confirmed label-invariant
  scene prediction; agency-driven post-crossing recovery) — NOT appearance re-ID. **Bonus insight that turns the
  blocker into a feature:** the hard 56%-correct seed TAUGHT the predictor to ignore agency; a SOFT-routed identity
  (action weighted by P(player=slot)) both tolerates swaps AND restores a reliable agency signal so the predictor
  can actually learn the player's response. Build-2's re-ID "failure" was the wrong objective; identity was never
  load-bearing for scene prediction. **This revives the in-thesis Combat path** — redundancy is greenlit, and it
  scales to the many-slot / concurrent-phenomena future far better than per-object appearance re-ID.

### Combat BUILD-3 — soft identity + belief-routed action: mechanism BUILT; agency-use NOT demonstrated (off-ramp)
Built the redundancy mechanism: a backward-compatible `models.py` change (`RelationalPredictor.forward(route=...)`
— soft per-slot action injection; route=one-hot ≡ the old `effector_slot`, max diff 0.0, phase-1 regression passes)
+ a soft belief `P(slot=player)` from observed action↔(translation, 2× foveated Δθ) + belief-routed retrain.
(`entity_jepa_combat_redund.pt`, `combat_redundancy.py`.)
- **Belief quality:** mean max-P **0.66** (right ~⅔ of the time, soft) — better than the 56% hard seed, not sharp.
- **The decisive agency-use gate is UNMEASURABLE in position space.** The combat binder's slots have very low
  batch-variance (ss 0.001 C2 / 0.006 fused, vs ~0.05 needed), so the linear slot→position readout is
  ill-conditioned and the rollout BLOWS UP (player err 2000–6000px on a 200px field; even CV decodes to 90px).
  True-position binding conditions fine (swap-cost test, 1.6–10.6px); seed-bound slots do not. The "true-action
  beats NOOP in px" gate can't be run on this predictor.
- **Slot-space (readout-free) proxy: belief-routing ≈ hard-routing.** Both use the action only WEAKLY and EQUALLY
  — redundancy true 0.15 vs NOOP 0.21; baseline 0.16 vs 0.23 (~30% each). Soft routing did NOT improve agency-use.
- **Verdict (pre-registered off-ramp): a deeper action-conditioning problem in the predictor, NOT a redundancy
  failure.** Combat under-conditions on the action for fundamental reasons — rotate-in-place has ~0 position
  effect, the translation signal is small (2px/f) and noisy, and seed-bound slots are low-variance
  (readout-amplifying) — independent of soft-vs-hard routing. Belief-routing alone (~⅔-confident) does not make
  this predictor use agency. The redundancy MECHANISM is banked and architecturally correct for swap-tolerance
  (perm-equivariance stands); the soft-routing `models.py` change is kept (backward-compatible, phase-1 safe).
- **Recommendation: off-ramp.** Combat's open problem is now REPRESENTATIONAL (a robust higher-variance state code
  + a stronger action→state signal), not identity. After five Combat builds, the N=3 generalization headline is
  best served by **Space Invaders** (distinct entities, larger sprites, working appearance detector, no
  rotation/identity/agency-conditioning walls); Combat's action-conditioning is a deliberate research item.

### Combat BUILD-4 — orientation in the slot STATE (pose-aware): readout FIXED, agency gate FAILS → residual = agency-LEARNING SNR
Put a per-frame orientation tensor o=[m20−m02, 2·m11]/(m20+m02) (∝[cos2θ,sin2θ]·anisotropy, wrap-free,
magnitude=confidence) — foveated 2× motion-masked moment read — into the slot via a backward-compatible `models.py`
change (`bind_cond(ori=...)` + `ori_mlp`; ori=None ≡ original path, base Breakout loads + predicts bit-identical →
phase-1 regression PASS). Retrained with orientation-in-state + belief-routed action. (`entity_jepa_combat_pose.pt`,
`combat_orientation_state.py`, `results/combat_orientation_state.npz`.)
- **WIN — the readout ill-conditioning is SOLVED.** Slot batch-variance rose **0.001/0.006 → 0.20** and held stable
  (no collapse; ss ~0.18 through training), past the ~0.05 the readout needs. The o-readout beats CV (0.160 vs
  0.176) — the model *perceives* orientation. Addresses build-3's rollout-blowup cause; the prerequisite the
  deferred aiming/precision arc needs (where the effector points).
- **FAIL — the decisive agency gate.** The action does NOT drive Δθ in-model: orientation-prediction error is
  IDENTICAL under true-action vs NOOP (**0.160 vs 0.161**); the raw slot-space gap shrank to ~16% (build-3 ~30%) and
  is not on the orientation dims. Even with a strong, conditioned orientation state, the model predicts orientation
  by extrapolation (beats CV) but **won't condition it on the action**.
- **Residual, precisely isolated (pre-registered off-ramp): agency-LEARNING from a low-SNR action effect — NOT
  perception, identity, or readout** (all now addressed). The action→Δθ signal is real in the DATA (+0.55 windowed,
  build-2) but too low-SNR PER-STEP (a 5px sprite's rotation, + soft ~66% belief-routing) for the predictor to learn
  that the action causes it.
- **Verdict & recommendation:** STOP per the off-ramp (don't chase the pixel rollout). Clean transferable finding:
  **agency-conditioning is learnable only when the action's effect on OBSERVABLE state is high-SNR.** Space Invaders'
  effector TRANSLATES (high-SNR action→Δposition) ⇒ learnable agency, clean N=3. Combat's rotate-in-place agency is
  the deep research residual. Six Combat builds peeled the stack to its base: perception ✓, identity ✓ (dissolved),
  readout ✓ (pose-state) — agency-learning-SNR is the floor.

### Combat BUILD-5 — isolate the agency floor: it was NOT observability (REVERSES build-4); agency is learnable
Build-4 concluded "agency-learning-SNR floor (action doesn't drive Δθ)". Build-5 isolated the cause and OVERTURNS
that. (`combat_agency_floor.py`, `results/combat_agency_floor*.npz`.)
- **Step 0a — the orientation WINDOW was broken (root cause).** Build-4's moment support came from the FRAME-DIFF
  bbox (`_mask_bbox`), which under TRANSLATION is the body edges only — the thin barrel barely sweeps and is
  DROPPED → body≈square → o≈0 → θ collapses (the GIFs' |o|→0 on straight). Fix = object-based-attention proto-object
  region-grow (LOCATE with the seed, DELIMIT by a contour-bounded connected component of intensity-similar pixels,
  so the whole figure incl. the barrel is the support, rotation-independent, no fixed R). Result: barrel-vec tracks
  true heading at **4–5° straight AND turning** (build-4 motion-bbox: 20°), moments 11°, **no collapse**. (The
  foveation-sweep's "barrel-vec dead" was an artifact of the barrel-excluding window — void.)
- **Step 1 — per-step ceiling: +0.59, NOT an observability floor.** Per-STEP action→Δθ on the clean MOMENTS-axis
  read (mod-180, flip-free) under oracle routing = **+0.59** on rotation frames (SNR **23×**: turn |Δθ| 7.5° vs
  straight 0.3°). ≥0.30 ⇒ the signal IS learnable. (Barrel-vec gave only +0.11 — 360° sign-flips; use moments for
  Δθ. The windowed +0.55 from build-2 was never the issue — the per-step signal is strong once the WINDOW is right.)
- **Step 2 — oracle-routed retrain on the clean read: agency LEARNED.** Retrained the pose-state model with the
  proto-object orientation read + oracle routing → orientation-prediction **true-action 0.131 < NOOP 0.225** (build-4
  was 0.160≈0.161). The model now USES the action to drive Δθ.
- **Verdict (decision tree, first branch): the floor was the BROKEN WINDOW + the 66% belief-routing dilution —
  both tractable — NOT observability.** Build-4's "agency floor" was a perception-windowing artifact + routing
  noise, not a 5px sensor wall. **Sprite bump NOT licensed.** Methodological law refined: validate the orientation
  WINDOW includes the discriminative part before concluding an observability floor; a windowed data-correlation
  certifies neither per-step learnability nor a floor.
- **Next (build-6, evidence-chosen): deploy the proto-object read + a STRONGER belief** (sharper / longer-accumulation
  P(slot=player), or build-3 soft-routing on the clean read) and re-run the gate WITHOUT oracle — if the stronger
  belief approaches the oracle result (true≪NOOP), Combat agency is solved end-to-end in-thesis. **Combat is
  revived as tractable, not a wall.**

### Combat BUILD-6 — agency END-TO-END (no oracle): GATE PASSES; residual localized to tracker identity
Fixed the barrel-out-of-frame game bug first (`sim/combat.py`: clamp the centre to the full barrel reach 1.30·tank
+ margin from every edge — verified 0/4800 frames with any tank pixel on the border; sim tests pass). On the fixed
geometry the proto-object read sharpens (barrel-vec **2°**, per-step action→Δθ **+0.90**). Then deployed the
proto-object orientation read + a SOFT belief P(slot=player) from action↔(translation, clean Δθ), retrained, and
re-gated WITHOUT the oracle. (`combat_agency_endtoend.py`, `results/combat_agency_endtoend*.npz`.)
- **No-oracle gate PASSES:** orientation-pred **TRUE 0.159 ≪ NOOP 0.281** (CV 0.142), margin **0.122** — comparable
  to / exceeding the build-5 ORACLE margin (0.131 vs 0.225, margin 0.094). The deployed belief routes the action;
  the predictor uses agency with NO oracle, NO per-game cue. **Combat agency works end-to-end in-thesis.**
- **Coupling result (the honest nuance):** the belief is only **50%** argmax-accurate over ALL frames — but **97%**
  at TRUE positions. The gap is the fused tracker's **identity stability (66%** — it swaps which tank a slot follows
  at crossings), which corrupts the windowed belief. So the agency CUE is excellent; the belief is tracker-limited
  yet accurate on the decision-relevant TURN frames (where the agency signal is strong and NOOP can't predict the
  turn), which is why the gate passes. (Note: build-3's "66%" was max-P CONFIDENCE, not accuracy — corrected here.)
- **Caveat:** the predictor USES the action (beats NOOP) but does NOT yet beat constant-velocity on ABSOLUTE
  orientation (CV 0.142 < TRUE 0.159) — a prediction-QUALITY matter (the banked slot-precision/dynamics ceiling),
  separate from the agency question (true≪NOOP), which passes.
- **Residual, precisely localized (the last factor): tracker IDENTITY stability (66%)** caps the belief — NOT
  observability (settled), NOT the read (97% at true positions), NOT accumulation. Per the swap-cost result this
  costs SCENE prediction ~0; and a belief-driven re-ID on the CLEAN read (build-2's idea, which failed only because
  its read was the broken motion-bbox; the clean read is 97%-discriminative at true positions) is the tractable
  thread to sharpen it. **Remaining for full closure: the capstone decorrelated separation/rollout gate on the
  end-to-end model.**

### Combat CAPSTONE — full scene gate: does NOT close Combat (the agency gate was necessary, not sufficient)
Ran the full scene gate on the end-to-end model (`combat_capstone.py`, `results/combat_capstone.npz`). Honest
negative — the narrow agency gate (true≪NOOP) did NOT survive the fuller scene tests:
- **(A) Separation: still ENTANGLED.** slot→tank gap **+0.058**, slot→opponent **+0.106** (need ≥0.30). Opponent
  improved vs build-1 (−0.09→+0.11) but the tank regressed (+0.13→+0.06); neither separates — binding is
  identity-capped (the 66% tracker).
- **(B) Scene rollout: poor AND belief-dependent.** 6-step position error belief-correct **60px** vs belief-wrong
  **78px** (200×240 field) — large (readout/rollout-limited) and a ~30% belief gap, so the swap-cost "scene-cost
  ≈0" prediction is NOT cleanly confirmed end-to-end (likely confounded — belief-wrong frames coincide with
  crossings where localization is also worse).
- **(C) Orientation does NOT beat CV, even at turn-onset.** TRUE **0.345** vs CV **0.343** at onset (n=168);
  aggregate 0.360 vs 0.357. The action-conditioned predictor is CV-like — it does not ANTICIPATE the onset turn
  (the "bounce-beating" analogy fails). The agency true<NOOP margin is a weak nudge, not orientation dynamics the
  model predicts better than extrapolation.
- **Verdict: Combat is NOT the bound N=3 result.** The agency CUE/mechanism is real (action carries used info;
  perception/observability/read all solved), but the full scene world model is limited by TWO recurring residuals:
  (1) tracker IDENTITY (66% → separation entangled, belief 50%, rollout belief-dependent); (2) prediction QUALITY
  (orientation ≈ CV — the slot-precision/dynamics ceiling banked since phase 1). Neither is observability.
- **Honest options:** (a) build-7 — use the now-CLEAN 97%-at-true-positions agency cue to drive belief-based re-ID
  → stable identity → sharper belief + cleaner binding (the tractable identity thread), and/or attack the
  prediction-quality ceiling; or (b) **Space Invaders** for a clean N=3 (translating effector = high-SNR agency,
  distinct non-crossing entities = no identity wall, no orientation-dynamics burden). Combat is an
  exhaustively-localized hard case; the headline N=3 is faster via Space Invaders.

### PERCEPTION FRONT-END UNIFICATION — one variable-count motion⊕appearance seed across all 3 games (2026-06-22)
The last per-game scaffold in perception is **selection-by-game** (learned Transporter for Breakout/Pong vs explicit
blob-MOT for Combat). Tested whether ONE self-calibrated `FusedFrontEnd` (magno frame-diff ⊕ parvo appearance
region-grow → CV+Hungarian+coast tracker → variable-count tracks) replaces it, zero per-game constants.
`fused_frontend.py`, `fused_frontend_optimize.py`, `fused_gate1_breakout.py`, full report in
`PERCEPTION_FRONTEND_UNIFICATION_REPORT.md`.

- **Generality audit (constants → calibration):** θ_bg = adaptive 3-class Otsu (+ STATIC-FIELD subtraction via the
  temporal median ⇒ walls/bricks excluded for ANY # of intensity levels, where a single threshold fails on
  Breakout's multi-level bricks); θ_d = 0.3·θ_bg; size-split ρ = 1-D 2-means valley; gate = gate_c·p90(motion);
  residual knobs (kill/confirm/min_move/ρ-scale) by **cross-game ES** on a LABEL-FREE downstream objective (JEPA
  multi-step align + motion-weighted recon), Combat+Pong joint, **Breakout HELD OUT**. Zero per-game branches.
- **VERDICT: FAIL at Gate 1 (Breakout binding).** PERCEPTION coverage UNIFIES and even improves (Combat tanks
  81→99%, parvo catches the still-aiming tank; Breakout ball-in-seed-slots 97%). But BINDING PRECISION fails: fused
  ball-slot→ball R² **+0.49** vs **+1.00** for both the learned Transporter AND a simple precise blob seed. And
  Combat shells don't recover (69% vs blob-MOT 88%) — they are downstream-cheap so the label-free ES won't pressure
  them (two objectives tried, incl. motion-weighted-recon coverage).
- **Follow-up split (the precise diagnosis):** ORACLE-IDENTITY pinning (assign each fused detection to a slot by
  nearest TRUE entity, same noisy centroids) recovers Breakout to **+1.00** ⇒ the +0.49 loss is **identity CHURN,
  not centroid precision**. BUT a self-contained PERSISTENCE-KEYED identity-pin can't capture it — three
  implementations (track-maturity, slot-NN, slot-CV-bounce-robust) all scored +0.10–0.40, BELOW the +0.49 churning
  baseline (wider re-acq gates → ball↔paddle mis-association; CV overshoots a bounce by ~2×speed). The real wall is
  robust DATA ASSOCIATION through bounces/clutter — supplied by true state or a LEARNED tracker, NOT a persistence
  threshold.
- **DECISION:** keep per-game seed; the descaffolding ladder is **NOT closed**. The one-mechanism path is a LEARNED
  variable-count tracker (learned re-id/association), the deferred differentiable build (soft-attention collapse
  risk). Net: perception coverage generalizes; variable-count binding **association** does not. `SEED_MODE`/per-game
  seed stands.
