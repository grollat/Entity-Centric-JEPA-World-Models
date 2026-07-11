# STATUS — Entity-Centric JEPA World Model

_Living doc; current phase, validated facts, open problems. Updated 2026-06-13._

## Current phase
**GENERALIZATION rung 1 (UNSUPERVISED BINDING) — ✅ DONE (GEN1c, 2026-06-13).** The deployed agent path is
PIXELS-ONLY: binder seed + slot→position readout both derive from frames, the live `g3b_winsweep` closed loop is
rewired, and both bank gates clear. `jepa/transporter_seed.py` seeds from Transporter keypoints; identity is
self-discovered per episode (FIRE to launch → LEFT/RIGHT probe-wiggle reveals the effector → motion picks the ball;
**100% stable** ball_ch5/paddle_ch1), maintained by the stable detectors; calibration self-derived vs the
motion-blob (no true state). Config B (ball←motion-snap 3.0px, paddle←kp 3.1px). Gates: specialization
**ball/paddle slots R² 1.00/1.00** (off-diag clean); bounce-rollout budget **9.0px ≤16.5, beats-CV 8/8**;
readout pseudo-label **parity 0.998=0.998**; english offset removable free (corr 1.000); **audit-after INFERENCE
column CLEAN** (0 blocking seed/position reads); **pixel-seed BFO holds ball/paddle continuants+positions
ENCODED+USED**; closed loop **12.6±0.5 b/1k-tk** (in band). Frozen modules — inputs swapped only. Only remaining
sim reads: initial `O` (**rung 2**), `L_occ` grids (**rung 4**), both flagged. Reports: GEN1c_FOLDIN_REPORT.md;
jepa/{transporter_seed,gen1c_foldin,audit_feeds}.py, results/gen1c_stage{3,4}.npz, privileged_feeds.txt,
bfo_scorecard_breakout_combined_pixelseed.{md,json}, gen1c_winsweep_pixelseed.gif.

**GENERALIZATION rung 2 (FIELD = explained-away residual, no grid) — Stage-0 gate + non-grid guard PASS; build
pending (2026-06-13).** Field := dense spatial residual of the frozen conv1 feature map after the entity slots
are masked (variant M, pixels-only, no grid/brick/region constants). Stage-0 double dissociation: bricks survive
(residual present-vs-empty **0.998** bal-acc ≫ 0.56 slot-floor, same-location framing defeats the partition
shortcut) AND entities removed (paddle decode 0.87→**0.05**; energy map: brick band bright, entity/play regions
dark). **Non-grid generalization guard PASS** (the real test): the SAME construction carries OFF-lattice structure
— random-scatter **0.951**, lanes **0.897** (bar ≥0.75) — so gridness is removed, not re-fit. Honest caveat: the
mechanism is conv1 generic blob-detection (position-general dense residual), not a learned scene abstraction.
**Stage 1+2 RAN — coupling held at the post-coupling checkpoint (PARTIAL, not passing).** `jepa/residual_field.py`
ResidualCoupling: each slot reads the dense conv1 residual at its OWN velocity-anchored-ahead position (no grid,
no region mask, no slot naming); shared zero-init MLP injects into every slot; small break head = entity→env update.
After fixing two self-inflicted bugs (entity-mask was zeroing the approaching brick → read AHEAD; static readers
sat in the brick band → moved to the play area): present-bounce **0.59** (bar ≥0.75, ref 0.79), ghost 0.070
(bar ≤0.06), routing argmax = **paddle (s1=0.75 vs ball s0=0.74)** — MIS-ROUTED by a hair (focus-v1/v2 failure
mode), mutable break-loc R² ~0. **The signal IS in the residual** (Stage-0 occupancy 0.998 linearly) — the
coupling just can't extract reverse+route+localize from the RAW 32-ch dense read as cleanly as v2.1 did from a
clean occupancy scalar. HELD for grollat's call between: (1) occupancy-readout fallback (scalar presence off the
residual → coupling; easy pass but adds a NOTED presence/absence scaffold); (2) focus-v2 speed-σ read for routing
(cleaner, riskier). `jepa/gen2_residual.py` (stage2), results/gen2_coupling.npz, gen2_coupling.pt.
NEXT after coupling passes = Stage 3 closed-loop + de-privilege initial `O` → Stage 4 banking.
**DIAGNOSTIC PASS (2026-06-13, no banking) — chose the fix:** probes A/B/C on the failed coupling.
present-bounce: learned-all-slot 0.59, hard-route-ball 0.53 (→ NOT routing-bound), dim-sweep ~0.59,
HAND scalar present-flag 0.68, **HAND 3×3 occ-neighborhood 0.74** (v2.1 ref 0.79). VERDICT = READ-GEOMETRY-
bound, NOT a mechanism wall: the coupling read a single grid_sample POINT, losing the bounce DIRECTION
(which side the brick is on). **Chosen fix (held, not implemented): continuous 3×3 residual-NEIGHBORHOOD
read (grid-free, no scaffold, no presence/absence assumption).** Expected ~0.74 = BORDERLINE; ~0.05
harness-vs-v2.1 gap (reversal metric/case-mix/anchor) worth one look. Probe C (mutable) CONFOUNDED/
inconclusive — proper occ-head writeability test not built. `jepa/gen2_coupling_diagnose.py`,
results/gen2_probe{A,C}*.npz, gen2_diagnose.log.
**3×3 GEOMETRY FIX (2026-06-13) — BOUNCE BANKED, write/routing still open.** Replaced the single-point
read with a continuous 3×3 residual-neighborhood read (aperture a=0.1 = 1 conv1 cell; grid-free, no
region mask, no presence scalar; routing PINNED to ball this pass). Harness reconciled: v2.1-on-this-harness
present-bounce **0.76** (the 0.79 was partly metric). 3×3 residual: present-bounce **0.88** (BEATS v2.1!),
ghost 0.047 — the dense read carries richer sub-cell geometry than the binary grid. BOUNCE (env→entity) BANKED.
STILL OPEN: (1) WRITEABILITY (entity→env) UNMEASURED — probe confounded again (rad-0 mask hides the brick AT
the ball's cell that gets erased; R²0.00/recall1.00 = confound, not a read); fix = target the ENTERED cell
(visible in the unmasked 3×3). (2) ROUTING-IF-FREE still argmaxes to PADDLE (2.21 vs ball 1.07) — banks only
because pinned; rung-3 needs the speed-σ fix. Rung 2 does NOT close: routing pinned (rung3), write unmeasured,
closed-loop/de-privilege/BFO-receipt unrun. `jepa/gen2_geometric_read.py`, results/gen2_3x3_gate.npz,
gen2_harness_reconcile.npz, gen2_geom.log.
**FIELD-CONSTRUCTION SETTLED (2026-06-13) — the mask is UNNECESSARY.** Two-axis gate (capability ×
FACTORIZATION) on field variants. New probe = slot-reliance: zero the slots → ball-prediction must
collapse. Baseline(mask) reliance **33.5×** (err 3px→84px) = slots load-bearing (re-confirms the
entity-centric thesis). **V3 (full conv map, NO masking) PASSES BOTH:** present-bounce **0.91** (>baseline
0.88, contact-hole gone), ghost 0.045, slot-reliance **35.1×** (≥ baseline). Simplest variant wins → V1
bottleneck / V2 inpaint NOT needed. WHY factorization survives full-scene: the field is a single-frame map
carrying position/occupancy, but DYNAMICS (velocity) live in the slot window-diff → zeroing slots kills the
velocity the predictor needs regardless of the field. Slots & field factorize by INFORMATION TYPE
(dynamics vs static scene), not spatial subtraction. CAVEAT: writeability STILL unmeasured — R²0 is a 3rd
confound (entered-cell target ~all-empty, no variance); needs present-cases-only flip-recall. Rung 2 still
NOT closed: write unmeasured, routing pinned (rung3), closed-loop/de-privilege/BFO unrun.
`jepa/gen2_field_factorization.py`, results/gen2_{slotreliance_baseline,V3_fullscene}.npz, gen2_factorization.log.
**WRITEABILITY pass (2026-06-13) — STILL UNMEASURED (4th confound caught by the oracle control).** Built
the rollout flip-recall measurement (contact cells only, model's own ball, carried field) with null/shortcut/
oracle controls. Stage-0 audit clean (bricks flip AT the event tick; 363/30eps positives). BUT the oracle
control FAILED its self-check: oracle 0.16 (must be ~1.0) and BELOW the model 0.40 — impossible for a ceiling
→ metric mis-specified. Root cause = GRANULARITY: bricks break per-TICK, the model rolls per-STRIDE (3); my
oracle flipped a single stride-start cell → misses mid-stride breaks. Valid bits: null 0.00 (metric sees
positives), 1001 true flips. INVALID: model/oracle gap. Verdict: the STRIDED ROLLOUT is the obstacle to a
per-tick write measurement. Fix (Stage-0, not patched blind) = per-tick field rollout OR path-based oracle
(+ matched strided ceiling). 4 confounds now: mask-hole → loc-regression → low-variance → stride/per-tick.
`jepa/gen2_writeability.py`, results/gen2_write_rollout.npz.
**WRITEABILITY LOCALIZED (2026-06-13) — REPRESENTATION-blocked, fix pre-aimed.** Reframed to stride-3
depletion + bounce-consistency, gated by a static-decode PRECHECK: can the full-scene residual express
'this occupied cell flips this stride'? **FAIL: bal-acc 0.647 < 0.75** (88k occupied-cell samples, 226
flips). So the residual carries OCCUPANCY (0.998) but NOT the ERASE EVENT (0.647 ≈ chance) — the write was
never enactment/routing/metric, it's that the STATIC field read can't represent erasure. Mechanism: a flip
is the ball COINCIDING+MOVING INTO a brick = a DIFFERENTIAL/temporal signal; conv1 static read can't
resolve it. The model HAS a motion channel (motion_conv frame-diffs, used in binding) but the FIELD read
omits it. The precheck did its job: stopped before measuring enactment of an unrepresentable signal (no 5th
confound). Fix (pre-aimed, SEPARATE pass) = temporal-diff/differential field channel. 4 measurement confounds
finally resolved to 1 representational cause. `jepa/gen2_writeability_depletion.py`, results/gen2_write_decode_precheck.npz.
**DIFFERENTIAL-CHANNEL pass (2026-06-13) — channel UNNEEDED; representability was a single-point artifact.**
Re-ran the precheck with the 3×3 read (what the coupling actually uses): presence-only **0.774 ≥ 0.75**
(the 0.647 FAIL was single-point, no geometry — same bug as the bounce); presence⊕tempdiff 0.756 (tempdiff
doesn't help). So erasure IS representable; no temporal-diff channel needed. Ran the depletion+bounce harness:
STAGE-2 bounce-consistency BROKEN (0 bounces detected → ghost 0/0 vacuous); STAGE-1 depletion count-MAE model
0.8 > shortcut 0.2 (weak metric — count not which-cell). So write ENACTMENT in rollout STILL unmeasured (5th
attempt; failure migrated mask→location→variance→granularity→represent(false)→broken-bounce-detector).
META: the write MECHANISM is established (representable 0.774; v2.1 next_occ R²0.98 single-step); what
resists is rollout-fidelity, entangled with the slot-precision/drift ceiling (a deferred issue). REC: bank
representable+single-step write, move to rung-3 routing / closed-loop, treat rollout-write-fidelity as
deferred — OR a deliberately-scoped probe (working bounce-detector + which-cell metric) as its own pass.
`jepa/gen2_differential_channel.py`, results/gen2_write_decode_diff.npz, gen2_depletion_rollout.npz.
**RUNG 3 (emergent routing, remove BALL_SLOT pin) — ✅ DONE (2026-06-13, Stage-2 verdict; close-out held).**
Field-GATED coupling, subtractive empty-baseline: `corr_k = f(z_k,read_k) − f(z_k,∅)` → identically 0 on an
empty read (gate(0)=0 verified ‖corr‖=0.00e0). ONE shared f over ALL slots, no naming/region/appearance.
KEY CORRECTION: the prior "mis-route to paddle" was a METRIC ARTIFACT — ‖corr‖ rewards the paddle's BRIGHT
features (norm 1.6, argmax-on-ball 0%) but that correction is FUNCTIONALLY INERT (the frozen predictor's
relational attention doesn't act on it). The FUNCTIONAL metric (each slot's corr effect on the prediction,
pre-committed as the gate) shows the BALL dominates: **full-scene 91%** argmax-on-ball (Δpred ball 0.07 vs
others 0.01), masked 95%. Routing EMERGED on the banked FULL-SCENE field (no mask, no write-hole → no
routing↔write tension). No-regression HOLDS (bounce 0.90, ghost 0.053, slot-reliance 38.1×). Coupling now
FULLY DE-SCAFFOLDED (no BALL_SLOT). HELD at Stage-2 per spec; close-out next (de-privilege initial field +
audit clean, clearing-rate, BFO residual receipt) → then declare rung 2 DONE + architecture port-ready →
game-#2 portability test. `jepa/gen3_gated_coupling.py`, results/gen3_gate_sanity.npz, gen3_routing_gate.npz,
gen3_gated{,_masked,_full_func}.log.
**RUNG-2 CLOSE-OUT (2026-06-14, CODE WIRED — runs unexecuted this session, Python blocked by sandbox).**
De-privileged the LAST inference-path sim read: the initial occupancy `O` (seeded from `core.bricks` in
`g3b_winsweep.WM.act`) now comes from PIXELS via new `jepa/gen2_field_init.py` (`PixelFieldInit`: conv1
residual masked at the pixels-derived keypoints → 48-cell sample → per-cell logistic occupancy decode =
the Stage-0 0.998 construction reused; decoder fit OFFLINE vs true grid like fit_ball_readout, deploy
pixels-only). `WM` takes `pfi`, `act` uses `infer_O`; `--field {pixel,sim}` A/B. Frozen source untouched.
PRE-REGISTERED (NOT yet measured — execution denied): (1) `audit_feeds` INFERENCE column CLEAN (deployed
path now executes no true-state read, not just whitelisted); (2) closed-loop clearing-rate `--field pixel`
vs `sim` ref (yardstick 10–14, pixel-seed ~12.5; >~3 b/1k-tk drop below ~9 = NEGATIVE, report as one);
(3) BFO field/residual element = **ENCODED+USED** (from existing combined·pixelseed card: brick
field-ablation Δdynamics 61%; brick-from-slots only 0.56 — explicit field, not emergent). Confound: offline
true-grid decoder-fit is a TRAIN-role readout (same posture as every readout) — flag if grollat deems any
offline supervision a scaffold. NOT declaring rung-2 DONE — numbers must be run. Report:
RUNG2_CLOSEOUT_REPORT.md; jepa/gen2_field_init.py, jepa/g3b_winsweep.py (wiring).

---
## Prior (rung-1 lead-up)
**Rung 1 was substantially established before the fold-in.** v1 was
RETRACTED (it seeded from appearance constants ball=255/paddle=200-at-bottom = a smuggled scaffold; the
corr-1.000 "transparent swap" was vacuous). Honest redo with TWO appearance-free, training-free primitives,
which turn out COMPLEMENTARY: **ball ← temporal-difference motion (1px, always moving)**; **paddle ← frozen
conv1 feature-keypoint via spatial-softmax (ch#15, 6.6px AT-REST / 7.0px moving — solves the at-rest case
motion fails at 9%)**. No pixel-value or region constants anywhere. Stage-3 REAL gates under the imperfect
combined seed: ball-slot[ball 1.00/paddle 0.06], paddle-slot[paddle **0.95**/ball 0.06] (vs true-seed 1.00) —
specialization SURVIVES; only cost is the 7px paddle keypoint. Stage-4 robustness curve gives the budget:
binder tolerant to ~5px on specialization, but **downstream rollout budget ≈ 3px** (13.8px→15.4@2px→22.2@5px).
So: ball seed (1px) ✅ in budget; **paddle seed (7px) ❌ over budget = the open lever** (same precision theme).
FREE-vs-IMPORT decision = qualified FREE; grollat chose IMPORT Transporter.
**TRANSPORTER (Kulkarni 2019) trained from pixels only (jepa/transporter.py, 3500 steps, recon-mse 1e-4) →
unified appearance-free keypoint: BALL 3.6px (corr 1.00), PADDLE 0.5px AT-REST = 0.6px moving (corr 1.00).**
Paddle now well under the ~3px budget; ball 0.6px over (modest). The honest rung-1 seed (both entities, no
appearance constants, at-rest solved). TODO: fold the Transporter seed into the Stage-3 rung-1 gates and
declare rung-1 done if it holds. Reports: GEN1_BINDING_REPORT.md; jepa/gen1b_keypoints.py, jepa/gen1_binding_v2.py,
jepa/transporter.py.

**BFO PROBING FRAMEWORK built (2026-06-12)** — game-agnostic world-model scorecard. Engine (jepa/bfo_probe.py)
has ZERO game constants; declarative spec (jepa/bfo_specs/breakout.py) is the yardstick (eval-only). Each probe
= decode+baseline+USE (decode alone ⇒ at most ENCODED; must be USED by dynamics for ENCODED+USED; new cell
USED(decode-weak) for the inverse case). Breakout scorecard (base model) = 4/13 encoded+used, 10/13 present:
ball+paddle continuants & positions ✓✓ (sep 19×/6×, USE 1.0); ball.velocity ENCODED(use-weak); occurrents
10-24× lift but NOT enacted by the smooth predictor (readable not simulated); brick ABSENT from base slots
(lives in the separate field modules); effector role USED(decode-weak, cf 4.1×). Cross-game test = swap the
spec, diff scorecards. Reports: BFO_PROBING_REPORT.md, results/bfo_scorecard_breakout.{md,json}.

**LEARNED FOCAL ATTENTION rung (2026-06-12) — HONEST NEGATIVE: focus did NOT emerge.** Replaced the
hand-designed 3×3 position-indexed occupancy read (local_read, region-masked, ball-slot) with a shared
learned attention over the 6×8 field (every slot, no naming, no mask). Across 3 variants (vanilla /
+locality-prior / +sharp-window+broken-zero-init): present-bounce ~matches fixed (0.73-0.78 vs 0.79) but
via an AVERAGING SHORTCUT → ghost FAILS (0.22-0.36 vs 0.044), attention stays DIFFUSE (entropy 2.40-3.65 /
3.87), and focus mass on the TRUE collision cell is 1× base (random) in ALL THREE — the learned center
never tracks the ball's cell. No fast-ball upside (≤ fixed). Specialization mis-emerged (paddle slot, not
ball). KEY: position decodes from the ball slot at R²1.00, so slot→cell IS representable → this is a
LOSS-LANDSCAPE/optimization failure (averaging attractor), not representational. The position-indexed read
is a load-bearing inductive bias, not a removable convenience. Report: FOCUS_ATTENTION_REPORT.md, jepa/g2b_focus.py.
Next options (NOT auto-started): (a) aux self-supervision rewarding localization to break the averaging
attractor; (b) hard pointer at decoded position (re-imports position-indexing); (c) accept fixed read, move
to induce-field-from-pixels rung.

**NEXT (do NOT auto-start) = fold Transporter seed into rung-1 gates; then rung 2 (discovered field structure;
downstream to read "slot tracking entity k").** Precision is now an IN-Breakout lever.

---
## Prior phase
**CONTROL ARC CLOSED (honest negative) → led into GENERALIZATION.** Chronology below;
current state: english gap FIXED (v2.1-recipe-for-paddle, offset->vx corr 0.97 incl. edges), brick+english
COMPOSE (S0 passed), gate 4 brick-collision PASSED. The aiming necessity test then RAN and FAILED at a
robust n=84: WM-planner 0.05 ≈ reactive 0.00 (Fisher p=0.12), oracle-model 1.00. The thin n=26 read (0.12)
was small-sample noise; running it down reversed it (necessity NOT established, not even in kind). The whole
gap is **long-horizon slot-precision** (~12px/5-step drift compounds to ~50px over the 22-step routed shot
-> planner ranks offsets near-randomly; oracle proves everything else works). BANKED: the model learns
wall/brick/english dynamics; two (bricks, english) via the same decorrelate-cover-condition recipe (within-
game generalization); capabilities compose on a frozen core; aiming is solvable (oracle 1.00) and reaction-
impossible (reactive 0.00). **PRECISION REFRAMED (not a universal wall):** open-loop precision is
architecture-level but its impact is task-structure-dependent — Breakout aiming is the worst case (one-shot
ballistic, no feedback); a feedback-affording game (Combat/tanks) turns it into closed-loop trial-and-error
(model gives correction DIRECTION, feedback gives magnitude; "fewer trials than model-free" = the
sample-efficiency claim). So precision is a CROSS-GAME concern, deferred. **NEXT = complete generalization
(scaffold-removal ladder, GENERALIZATION_ROADMAP.md), keystone = UNSUPERVISED BINDING, BEFORE any
cross-game/tank/precision or efficiency work.** Reports: G3b_AIMING_REPORT.md, results/g3b_aiming.npz (n=84).
(Resolved: the g3b `random`-baseline npz reconciles — 2/84=0.024 ≈ reported 0.02; the flag was a 12-board run where random wasn't saved.)

---
_Chronology (most recent first):_

**G3b AIMING — BLOCKED by a newly-localized gap: the model can't predict the PADDLE ENGLISH (the aiming
control).** Gate 0 (band precheck) PASS: sparse boards have 84 direct (reaction-hittable) + 10 bounce-
required (reaction-can't-route) targets -> discriminating band non-empty. BUT the feasibility precheck
FAILED: english check (paddle offset -> outgoing vx) shows the model predicts ~straight-up (vx const +0.08)
REGARDLESS of offset, while true vx spans -2.4..+2.4 (corr -0.37). Aiming routes via the paddle english
(launch is fixed 35deg); a planner rolling this model would send every shot straight up -> CANNOT plan an
aim. So necessity test can't run on this model. LOCALIZATION (not planning failure, not brick failure):
the model captures ball-WALL + ball-BRICK bounces but NOT ball-PADDLE offset->angle (a fine rare-interaction
gap, structurally like the brick bounce pre-v2.1, and/or the 0.79/12px slot-precision ceiling at the paddle).
DECISION (fork resolved 2026-06-11): OPTION 1 — v2.1-recipe-for-the-paddle (offset-RICH data from a
policy that strikes across the full paddle width + offset-conditioned paddle bounce + make offset
NECESSARY via decorrelation), prechecks FIRST (coverage/confound on hit-offset, oracle offset->angle
learnability, counterfactual that the model ignores offset), then rerun G3b. Framed as the recipe's
SECOND instance = a within-game GENERALIZATION result (decorrelation recipe transfers across
interaction types); this finishes the WORKING AGENT, the current rung, before the generalization
ladder + efficiency. Bar = aiming BEATS REACTIVE on the band (necessity), not high absolute hit-rate.
Rejected (b) no-english task (contrived / risks reaction-solvable empty-band trap / dodges the real
control surface). The cheap precheck saved a multi-hour MPC that would have mis-read as "planning
fails". Claude Code building the paddle-english precheck+run now. jepa/g3b_aiming.py; results/g3b_gate0.npz.

**ENGLISH GAP FIXED (v2.1-for-the-paddle) — model now captures the aiming control.** Prechecks landed as
predicted: coverage starved (tracking 1% edge, std 2.5), oracle offset->vx corr 0.999 (clean linear, offset
already in slots), base averages (corr -0.37). HUMAN PLAY (breakout_sim/play.py, START+RECORD button ->
data/records_human) validated full-width hits (36% edge vs 1%) but thin (25 bounces); offset-rich POLICY
(data/records_english, 60 eps, 2069 bounces, 26% edge) supplied volume. v2.1-for-paddle = inject hit-offset
at the paddle bounce (masked, predictor FROZEN), train -> ENGLISH GATE corr -0.24(base) -> +0.97 (PASS).
EASIER than bricks (0.97 vs 0.79; coverage+conditioning, not missing-entity). The decorrelation/conditioning
recipe's SECOND instance = within-game GENERALIZATION (transfers across interaction types). jepa/g3b_english.py;
jepa/g3b_english.pt; results/g3b_english_gate.npz. NEXT: combine brick(g2b_v2.1)+english(g3b_english) injections
(disjoint masked regions) -> full aiming model -> G3b aiming MPC (necessity vs reactive+oracle on bounce-band).

**G3b CAPSTONE (aiming necessity test): NOT established, but LOCALIZED to slot-precision.** S0 composition
PASS (combined model = base + brick-inj(g2b_v2.1) + english-inj(g3b_english), disjoint masks: brick 0.79,
english 0.97, core ||d||=0 all preserved -> dynamics extend by ADDING masked frozen-core modules, not
retraining = banked result). Aiming MPC over paddle offsets, bounce-required band (n=26 targets/12 boards):
REACTIVE 0.00 (band discriminating - reaction can't route), ORACLE-MODEL 1.00 (task solvable, MPC machinery
correct), WM-MPC 0.12 (thin 12-board) -> 0.05 ROBUST (40 boards, n=84). NECESSITY NOT ESTABLISHED, NOT EVEN
IN KIND: WM 4/84 vs reactive 0/84 Fisher p=0.12 (NOT sig), WM 0.05 ~= RANDOM 0.02 (noise floor). The thin
sample (0.12) LIED; the robust run reversed it (gate-4 mean/thin-N lesson - caught before the writeup).
Gate2 WM/ORACLE=0.05 -> limiter is PRECISION not planning, and SEVERE (not polish - WM at the noise floor). WHY: a routed shot = ~22-step OPEN-LOOP rollout
(english->wall->brick); per-segment precision good (english 0.97, brick within catch-tol over 5 steps) but
~12px error COMPOUNDS past the ~23x10px target cell -> ranks wrong offset; re-basing can't help (aim commits
at the bounce). So ALL components built+validated+COMPOSED, task solvable+reaction-impossible, but the
SLOT-PRECISION ceiling (0.79/81%/12px, the SHELVED velocity thread) is the final blocker to the working
agent. NEXT (pre-registered): reconnect velocity-precision, now well-motivated (routed aim needs multi-bounce
path accurate to ~1 cell over ~20 steps), then rerun G3b. G3b_AIMING_REPORT.md; jepa/g3b_aiming_full.py;
results/g3b_aiming.npz + _output.txt.


**STRATEGY PIVOT: validate CONTROL, not velocity precision.** Three velocity levers (motion-content,
second-order, direct-velocity-head) all failed — each acted on the encoder/watching rep while the rot
lives in predicted slots under autoregression. Reframe: velocity precision is measured vs BASELINES
not the TASK; the model already learned the hard thing (bounce interactions, beats cv 2.7-12x).
Control-first ladder (G1a action->paddle, G1b catch-vs-miss, G1c tolerance, G2 reward heads, G3 planning).
Velocity precision revisited ONLY if a ball-side gate fails BECAUSE of ball-position error.

**G1a (action->paddle causal check): PASS — channel works AND magnitude accurate.** 3072 held-fixed-
state counterfactuals (confound broken). DIRECTION 100/100/99.8%, DISCRIMINABILITY 100% (separation
min 3.8/median 6.9px, never overlaps, center+near-wall), CURVATURE uniform (slope 0.31, no mean-
regression). The "29% attenuation" was a YARDSTICK ERROR: I compared vs held-3-ticks ideal (12px), but
the data's realized move per interval-start action is only -3.3/+3.4px (other 2 ticks vary) — the model
MATCHES the data conditional. No real attenuation; action channel fully de-risked. LESSON: measure vs
the DATA conditional, not an idealized baseline (same wrong-baseline discipline as paddle-tracks-ball).
A free data-side check settled it — the stride-1 retrain was unnecessary (killed). G1a_..._REPORT.md.
Foundation of control ladder de-risked -> G1b (catch-vs-miss) on review.

**G1b (keep-alive MPC): model COMPETENT but keep-alive is REACTION-SOLVABLE at every paddle speed.**
Gate1 PASS (tracker 29x random; realized reach 7.7px; catch tol +-18.5px). First full-model MPC FAILED
(106<random) -> diagnosed as G1a soft-paddle (model predicts 3.3px, deployment holds 12px -> overshoot);
FIXED by using model for ball-CROSSING prediction (bounces) + realized kinematics for paddle. Then model
matches tracker ceiling (100%, 0 misses in 12x1500 ticks) -> the pieces COMPOSE. BUT gate3 (beat CV) N.A.:
CV never misses. Paddle-speed sweep (act_ticks 3/2/1 = ~12/8/4px): fast & mid both CV-solvable (CV never
misses); slow breaks the task (tracker collapses to 1.2x random, unwinnable). Discriminating band EMPTY —
CV is a reactive re-basing controller that corrects after bounces whenever the paddle can reach; when it
can't, the task is unwinnable for everyone. Keep-alive is a REACTION task -> does NOT isolate the world
model's value. Visuals: results/g1b_keepalive.gif, results/g1b_prediction.gif + plots/g1b_pred_frame200.png
(model's predicted ball path + crossing overlay). Reports G1b_KEEPALIVE_REPORT.md, results/g1b*_output.txt.
NEXT: G3b aiming (plan multi-bounce trajectory to hit a chosen brick — reaction provably cannot) is the
discriminating test; needs G2 reward/event + brick-disappearance heads first. Also OPEN (user-requested):
sample-efficiency curve entity-JEPA vs pixel-CNN/MLP (the core thesis quantified).
Ordering decided (necessity before efficiency): G2 -> G3b -> sample-efficiency; A "geometric aiming"
shortcut REJECTED (would hide the representational hole behind an externally-fed grid).

**G2 (event/reward heads): THE SCAFFOLDED MODEL IS BLIND TO NON-SEEDED ENTITIES — measured.** Head on
frozen model. paddle_bounce predictable (best-F1 0.67, lives in seeded ball+paddle slots) but brick_hit
NOT (slots-only AP 0.16/F1 0.24 = ball-region-heuristic floor; the conditional scaffold seeds ball+paddle
only, bricks are generic static, never tracked). B-LIGHT (feed observed brick grid): AP doubles 0.16->0.34
but best-F1 caps 0.38 (<0.6 gate) -> gap is BOTH availability AND structure: a flat MLP can't spatially
bind ball-trajectory to grid-occupancy. So B-heavy = learn a SPATIALLY-STRUCTURED brick representation +
brick-dependent bounce rollout (ball stops bouncing off broken bricks), NOT just an input. This negative
result defines the next architecture phase (scaffolded-seeded -> unseeded-learned entities). G2_EVENTS_REPORT.md;
jepa/g2_events.py; ckpts g2_event_head{,_grid}.pt. NEXT: B-heavy (brick slots/encoder + brick-aware
bounce), re-gate brick_hit F1>0.6 + multi-step calibration, THEN G3b aiming, THEN sample-efficiency.

**G2b (mutable brick occupancy FIELD): NEGATIVE result on the decisive gate — frozen-core+residual does
not learn brick-dependent collision.** Target-density precheck PASS (supervise dense next-occupancy,
empty-frac 0.45, vs 0.06% change). Built field + position-indexed local read (grid_sample 3x3) + dense
occupancy head + zero-init residual bounce correction on the FROZEN core. Gates: TWO SEPARATE findings:
FINDING 1 (HEADLINE, architectural) gate 4: collision-bounce does NOT learn as a frozen-core residual
(FAIL, consistently BACKWARDS across 2 runs - present brick -> ball descends MORE). Collision is
entangled with core ball dynamics; the no-regression constraint forced frozen-core+additive-correction
which is exactly what fails. FIX = condition ball predictor on local field + train JOINTLY end-to-end
(occupancy-dependent bounce BY CONSTRUCTION). Generalizable: occupancy-dependent collision must be BUILT
INTO the dynamics core, not added to it. FINDING 2 (DEMOTED proxy, NOT architectural) gate 3: one-step
brick_hit caps F1 0.38, but no-model diagnostic (TRUE state->brick_hit) shows it's NEITHER representation
NOR stride: pos-only 0.27, +velocity 0.35, stride-1 0.15 (FINER IS WORSE). One-step brick_hit is a
DISCONTINUOUS geometric collision event (~3px flips clip/miss) a generic head can't learn even with
perfect state. Stride hypothesis TESTED & REFUTED. DEMOTE gate 3 - the capability lives at ROLLOUT level
(gate 4), not one-step F1. Gate 2 PASS (masked, 0% out-region). NEXT: B-heavy v2 targets gate 4 ONLY
(rollout collision-correctness w/ mid-rollout break); do NOT chase gate 3. field-not-slots structure is
right+reusable. G2b_BRICK_FIELD_REPORT.md; jepa/g2b_brickfield.py; results/g2b_*.txt.

**G2b v2 (joint input-injection): FAIL, but a CONFOUND not an architecture verdict.** v2 injected
occupancy into the predictor input + light joint fine-tune on 50/50 collision-enriched data. Result:
present-bounce 0.39 < empty-ghost 0.48 (incoherent). Read at the time as "input-injection < additive
residual," but raw-array review showed the real cause: nothing made occupancy NECESSARY — geometry and
occupancy were CONFOUNDED in the enriched set, so the predictor solved L_ball via the frozen core's
geometry-bounce and left occ_proj inert (the paddle-tracks-ball confound again). jepa/g2b_v2.py; results/g2b_v2_*.

**G2b v2.1 (decorrelated NATURAL data + gating): FIELD LEVER CONFIRMED (precheck 0 PASS).** Reframe:
the gap was a missing BEHAVIOR (aiming-like deep penetration), not a missing observation — supplied by
legal sparse-board natural play (data/records_sparse), NOT by forking/synthesizing (forking is eval-only;
training stays on the natural manifold). Caught + fixed two confounds by raw review before the run:
(a) occupancy-TIMING bug — the hit clears the brick same-tick, so g[t] reads EMPTY for present-bounce;
read at the approach tick (t-1, brick present). (b) NEIGHBOR-DENSITY confound — present-bounce sits in
denser neighborhoods (0.125 vs 0.052); the geometry-only confound check (col,row,subx,vybin) was blind
to it (neighbors-only AUC 0.69). Fixed by balancing on neighbor density; re-certified geometry+density
AUC 0.496. PRECHECK 0 (forms A/B/C, disjoint episode splits): FROZEN base (approach tick) 0.26 present /
0.03 empty; FORM B (input-injection) WINS present-bounce 0.81, ghost 0.04, per-case-gated 0.74; of the
collisions frozen MISSES, B recovers 78% (genuine new capability, preserves 90% of frozen hits). |Δ=vp-vg|
present 8.07 > empty 5.10 = genuine cell-gating, not density. So the field anticipates bounces pixels
alone can't (0.26->0.81); availability WAS part of the gap; v2's architecture was fine, the bug was the
confound (reframe vindicated). Ghost ~0.03 everywhere -> the corrected vy-RELATIVE reversal metric retires
the "ghost lives in the frozen core (0.48)" premise (that was the ascending-ball artifact of absolute
Δy<0) and Form C's signed-gate rationale. NEXT (green-lit w/ guardrails): full run = Form B + L_gate
(kept sign-AGNOSTIC so physics stays in L_ball, not encoded), injection MASKED to brick region (gate-1),
predictor FROZEN (train injection only), more data; gates per-ROW not pooled; DECISIVE = gate 4 rollout
(mutable field + mid-break) measuring TRAJECTORY not just reversal sign. jepa/g2b_v21.py, g2b_precheck0.py;
results/g2b_v2.1_*.npz. See GENERALIZATION_ROADMAP.md for scaffold-vs-claim + the removal ladder.

**G2b v2.1 FULL RUN: DECISIVE GATE 4 PASSES — brick-collision capability is REAL.** Form B masked
(±1 row above too, else top-row approaches above BTOP get zeroed -> row0 0.20), predictor FROZEN,
260 sparse eps. Gate1 PASS (masked by construction). Gate2 one-step present-bounce 0.79 UNIFORM
across rows (0.75-0.83) vs frozen 0.26 - below the 0.89 bar but a SLOT-PRECISION ceiling (oracle
true-state reversal AUC 1.000 -> not loss/arch). Gate3 ghost 0.044 PASS. L_GATE HURT (0.53 w/ vs 0.79
w/o) - post-decorrelation L_ball IS the gating signal; the margin loss over-constrained & fought it
(against the locked-L_gate assumption). GATE 4 (DECISIVE, trajectory not sign): model-present bounce
trajectory tracks TRUE bounce to 11.9px < 18.5px catch tol; present-vs-empty field divergence 19.2px
(field CAUSAL) -> PASS. The one-step 0.79 understates the rollout capability exactly as predicted.
v2.1 produces an occupancy-dependent MUTABLE brick-collision model good enough (within catch tol) for
aiming. results/G2b_v2.1_REPORT.md, results/g2b_v2.1_full.npz + _gate4.npz; jepa/g2b_v21_full.py;
jepa/g2b_v2.1.pt. NEXT: G3b aiming (honest necessity test, no grid oracle). Caveat: gate4 verifies
present-tracks-true-bounce + causal divergence, NOT empty-vs-sim-forked-passthrough (eval-only fork
would make it airtight). If aiming needs <12px, the 0.79 slot-precision ceiling reconnects to the
shelved velocity-precision thread.
PER-CASE REVIEW (reviewer, behind the gate-4 means): bounce_err is 81% within the ±18.5px catch
tol, NOT 100% (median 11.3, p90 23.7, max 38.6, 0% uncatchable). So single-bounce success 0.81 ->
compounds to ~0.66 over a 2-bounce shot (below the 0.80 the bar targets) — same slot-precision
ceiling at the trajectory level, consistent not contradictory. The causal-divergence claim is
weaker per-case than the means: "div 19.2 (per-case MAX) > err 11.9 (mean)" is max-vs-mean; per
case only 56% have div>err, median ratio 1.15 — field IS causal but the margin over tracking noise
is MODEST. Out-of-tol cases aren't field failures (their divergence is normal) -> limiter is slot
precision, matching oracle 1.000 vs model 0.79. L_GATE-HURT is a GENERALIZATION WIN: one fewer
hand-coded physics term; L_ball+decorrelated data carry the bounce (see GENERALIZATION_ROADMAP.md #7).
Gate4 saved only per-case scalars -> NEXT runs persist per-step xy paths (watch trajectory THROUGH
the break, the original brief's ask). Verdict: gate 4 PASSES for the single-bounce primitive;
multi-bounce aiming margin is precision-thin -> enter G3b expecting precision (not bricks) as the limiter.

**G3b (aiming necessity test): BLOCKED, cleanly localized to a THIRD averaged-fine-interaction gap —
paddle ENGLISH.** Gate 0 PASS (discriminating band non-empty: reaction hits direct targets, cannot
route to a chosen bounce-required brick). BUT the routed-aiming MPC can't run: the model can't predict
the paddle offset->outgoing-angle mapping (english). NOT a planning failure, NOT a brick failure (the
G2b v2.1 brick capability is real+validated) — the cheap precheck localized it before a wasted
multi-hour MPC. The model learned ball-wall and ball-brick bounces but AVERAGED OUT the ball-paddle
offset->angle map — structurally the SAME shape the brick bounce had before v2.1. This is the 3rd
instance of one failure mode (velocity-precision -> brick-bounce -> paddle-english): fine,
offset-dependent interactions get averaged out unless the causal variable is decorrelated and the
prediction conditioned on it. Root confound (analog of shielded lower rows): TrackingPolicy keeps the
ball centered -> paddle hit near offset~0 -> the strong-english edges are undersampled.
DECISION (fork resolved): OPTION 1 — apply the v2.1 recipe to the paddle (decorrelate hit-offset ->
outgoing angle; offset-RICH data from a policy that strikes across the full paddle width; condition
the paddle-bounce prediction on contact offset; make offset NECESSARY), framed as the recipe's SECOND
instance = a within-game GENERALIZATION result (the decorrelation recipe transfers across interaction
types), which is the current rung (finish the working agent) BEFORE generalization-ladder/efficiency.
Prechecks FIRST (coverage/confound on hit-offset; oracle offset->angle learnability; counterfactual
that the current model ignores offset) — same discipline that de-risked v2.1. Bar = aiming BEATS
REACTIVE on the band (necessity), NOT high absolute hit-rate (the gate-4 precision ceiling + english
precision cap absolute success). Rejected: option 2 (no-english necessity task — contrived / risks
reaction-solvable empty-band trap / dodges the real control surface). In parallel: v3 LaTeX writeup
banks G1a->G2b->G3b-localization + the recipe-generality framing. STATUS: Claude Code building the
paddle-english precheck+run now. Prompts: claude_code_G3b_aiming_necessity.md (+ paddle-english to come).

## (velocity-precision investigation — superseded by the control pivot)
**Phase B1 — DYNAMICS WORK WHEN BINDING IS GIVEN (qualified YES). The thesis's central
question has its first real answer.** Crutch-honest bounce rollout (`jepa/phaseb_rollout.py`,
seed 2 frames then roll with NO future frames): predicted BENDS at the bounce and beats
constant-velocity ~2× post-bounce (pred 14 vs const-vel 30 sim units), while const-vel sails
straight through the wall. The predictor propagated the velocity reversal from slot state alone
(no fed delta — crutch check passed). Qualifications: bend is PARTIAL (post-bounce ~15 units ≈
6px; y reverses, x drifts); ONE bounce window so far (tracking-0, brick hit) — needs wall/paddle
bounces across more windows before banking. Diagonal specialization re-confirmed at 2000 steps
(ball-slot ball 0.98 / paddle 0.36; paddle-slot ball 0.06) — note off-diag crept 0.12→0.36 from
the deep conv3 read. ball-slot predictor beats identity (0.00025<0.00032).
ROBUSTNESS CONFIRMED (80 bounce windows, `--multi`): beats constant-velocity on 7/8
(type,reversed-axis) geometries by 2.7-12× (brick/paddle/wall, x & y reversals). x-drift NOT
systematic (post-bounce |x-err| 3.43 < |y-err| 5.09, ratio 0.67) -> the tracking-0 x-wander
was one-off, not a reflection-law failure, AND the smear-creep confound is ruled out (no
systematic x corruption from the 0.36 off-diagonal). Lone weak spot: brick-x (side hits) ties
cv, but cv barely diverges there (uninformative test, likely data sparsity). So the residual is
bend-sharpening = CONTENT, not a relational fix.
COMPOUNDING TESTED (`--chain`, 61 multi-bounce windows): win HOLDS through 2 bounces
(pred/cv 0.69 @1, 0.52 @2), erodes by 3 (0.92, n=10). Doesn't explode after the 2nd bounce.
BUT the limiter is NOT bounce-handling — it's STRAIGHT-SEGMENT DRIFT: on 0-bounce steps pred
4.39 > cv 2.07 (ball-slot velocity imprecise -> ~4/step drift that cv doesn't have), and it
compounds over long rollouts. So the content lever (richer velocity in the slot) is doubly
motivated: fixes the partial bend AND the straight drift. Banked in PHASE_B_REPORT.md.
DRIFT DISAMBIGUATED (`--oracle-v`, 81 straight windows): free 4.90, teacher-forced (predictor
+ true velocity each step) 1.42, oracle const-vel 0.82, cv 0.00. Decomposition: CONTENT residual
3.48 (free->tf, DOMINANT, the lever) + MECHANISM residual 0.60 (tf->oracle, smaller, becomes the
limiter AFTER content is fixed). So content is the dominant fix, NOT the only one. If post-content
straight-drift floors at ~1.4 (not ~0.82), that's the 0.60 mechanism residual surfacing -> expected,
logged in advance, not a regression. GATE the content fix on the FREE-rollout autoregressive drift
(3.48 gap -> ~1.42), NOT the static velocity-from-state probe (probe = velocity on ENCODER slots;
drift = velocity on PREDICTED slots fed back; they can diverge).
CONTENT RUN RESULT (motion-content, `entity_jepa_phaseB1_motion.pt`): PRIMARY GATE FAILED.
oracle (encoder) 0.82->0.15 (encoder velocity sharpened 5x ✓), diagonal off-diag 0.36->0.17
(cleaner ✓, conv1-local), bounce win held ✓ — BUT free autoregressive drift 4.90->5.43 (WORSE,
target was ~1.42). The content read sharpened ENCODER slots but the drift is PREDICTED-slot
velocity — it structurally can't touch it (the encoder-vs-drift divergence, realized). REFRAME:
"content = free-tf=3.48" was mislabeled; free-tf is the encoder-vs-PREDICTED-slot gap = predictor
OUTPUT quality, not binder content. Re-decomp: predicted-slot degradation (free-tf=3.93) +
predictor mechanism (tf-oracle=1.35), BOTH predictor-side. Phase-A on-manifold theme recurring:
predicted slots drift off the encoder manifold under autoregression -> velocity degrades.
REAL LEVER (now adjudicated by `--pred-consistency`): predicted slots stay ON-MANIFOLD
(rel-MSE k7=0.009 ~0) but velocity-readability COLLAPSES 0.98->0.53. So NOT off-manifold drift
(consistency-loss off the table) -> RESIDUAL/INTEGRATION REFORMULATION, which fixes BOTH the
3.93 (autoregressive) AND 1.35 (mechanism) terms (collapse-to-one). Mechanism: velocity = slot
DIFFERENCE; differencing two nearly-equal on-manifold slots amplifies the tiny rel-MSE into large
relative error in the increment (differentiation amplifies noise). Whitened-residual align matches
absolute position, not the increment -> velocity rots while position holds.
DRIFT AUDIT (`--audit` on the motion baseline, two free reads before choosing the lever):
SCALE: baseline increment ratio 0.93 (NOT inflated; G0's std-jump was G0-specific). COVERAGE:
predicted velocity-readability encoder-readout 0.56 / fresh-readout 0.75 / ceiling 0.98 -> 0.22
genuinely MISSING (coverage) + 0.19 basis-mismatch, predominantly COVERAGE. HORIZON: gradual
decay step1 0.60 -> step5 0.47 -> step6 0.40, within the train horizon 5. Root: the increment is
supervised only for POSITION (align), never velocity. -> lever = WHITENED FULL-INCREMENT MATCHING
(supervise out_i vs encoder increment, in the multi-step rollout = the autoregressive free-TF
quantity none of the 3 levers touched; matches encoder scale 0.066 so can't inflate std like G0).
Running it (`entity_jepa_phaseB1_incr.pt`).

G0 DIRECT-VELOCITY-HEAD RESULT (`entity_jepa_phaseB1_g0.pt`): FAILED at the precondition.
Teacher-forced REGRESSED 1.42->3.58 (stop per spec); velocity-readability 0.53->0.28 (WORSE);
free drift 5.43->15. The 2D vel_head enriched the ENCODER slot (single-slot vel 0.26->0.57, std
0.07->0.17) but the PREDICTED slots under autoregression got worse — only the 2D projection of the
32-dim increment was constrained, rest noisy, and inflated std made increments harder to predict.
THIRD lever (motion-content / second-order / direct-velocity-head), SAME encoder-vs-predicted
divergence. Per the fork (TF regressed -> revert + lighter candidate): next = WHITENED-INCREMENT
MATCHING — supervise the predictor's FULL d_slot increment out_i against the encoder increment
(z_i^enc - z_{i-1}^enc) per-dim whitened (the exact quantity the readability probe reads, full
space), no new head, no std inflation. First-order motion (`entity_jepa_phaseB1_motion.pt`) stays
the protected baseline.

SECOND-ORDER RESULT (`entity_jepa_phaseB1_so.pt`): FAILED, regressed every dynamics gate.
velocity-readability 0.53->0.02 (cratered), free drift 5.43->36 (7x worse), carried-v reverses
only 8% magnitude at bounces, predictor TIES identity (was beating). Cause = the OPEN-LOOP
INTEGRATION DRIFT predicted as the N+2: x<-x+v double-integrates v's error; the re-grounding only
anchors v during TRAINING (encoder windows, vground->0) but at INFERENCE the free rollout has no
encoder to ground against -> v runs open-loop, drifts, compounds into x. So explicit-velocity
integration is the WRONG reading of "residual reformulation". BEST MODEL REMAINS first-order
motion (`entity_jepa_phaseB1_motion.pt`: vel-readability 0.53, free drift 5.43, beats identity,
diagonal 0.17). Next reading of the lever: a VELOCITY-CONSISTENCY LOSS on the FIRST-ORDER
predictor (supervise predicted slot-pairs to be velocity-readable) — closed-loop, no open
integration. (superseded) second-order integration — carry velocity as explicit slot state (x<-x+v, v<-v+pred)
instead of first-order (x<-x+pred where the increment IS the noisy velocity). Keep the
motion-content binder (it's the SHARP encoder reference 0.15/0.17 the predictor fix is measured
against — load-bearing, not just a side win).
METHODOLOGICAL PATTERN (noted): this is the 4th time a fix at layer N localized the problem to
N+1 (laziness->swamping->smearing->RF-blending->encoder-sharp-but-predictor-drifts). The ladder
is working; each negative result is a localization. Expect "predictor-side" to be a REGION not a
single fix — the residual reformulation may reveal an N+2 (e.g. bounce-step velocity, or the 1.35
floor). Honest framing: dynamics-precision converging, NOT one-run-away; limiter now inside the
predictor, residual-reformulation is the next lever.
Keep the cleaner diagonal as a side win. (superseded) old plan: GATE on STRAIGHT-DRIFT to cv parity
(the accumulating limiter, not the bounce); then re-confirm the bounce win (--multi) AND the
diagonal AND the crutch check. THEN B2 scaffold relaxation. (3-bounce bin n=10 is thin; confirm
erosion-by-3 with more windows when convenient.) Order locked: dynamics precision before relaxing binding.

## Phase B1 — earlier milestones
**BINDING SOLVED (specialization diagonal) via position-indexed conv1 read.**
Position-indexed bilinear sampling from conv1 (RF 8px ≪ 37px entity spacing) + conv3 content,
replacing the smearing cross-attention. On RANDOM data (uncorrelated): ball-slot decodes ball
0.97 / paddle **0.12** (was 0.86), paddle-slot paddle 0.99 / ball 0.04 → **DIAGONAL ✓**. The
receptive-field analysis was the real root cause (resolution ≠ RF). First clean one-slot-per-
object in the whole project. (`entity_jepa_phaseB1_posbind.pt`.)
BUT ball-slot predictor still TIES identity (inv_pred=inv_identity=0.00024): specialization is
clean but the slot carries little CONTENT — we always sample conv1 AT the ball, so local
appearance is ~constant ("always a ball blob") and std_ball ~0.07 rides on the position seed.
Per the predicted signal: problem moved from binding (solved) to content. Next: give the slot
richer content/state (e.g. a small patch read or motion features) so the predictor has
something to beat identity on; then re-test ball-slot identity -> bounce rollout.

## Phase B1 history (superseded)
**FEATURE-MAP RESOLUTION blocker (now fixed by the conv1 read above).**
Added a locality knob τ (Gaussian spatial prior on slot attention; τ→0 hard-local,
τ→∞ global; one dial for the B1→B2→C ladder). Hard-local (τ=0.15) works — attention
localizes to seeded positions, ball-slot std healthier (0.19 vs 0.07 smeared). The smearing
metric was confounded by data correlation (tracking corr(ball,paddle)=0.999 vs random 0.154);
controlled by probing on random data. BUT even on uncorrelated data the ball slot still
decodes paddle at 0.86 — genuine residual smearing, because the **CNN feature map is 7×7** so
each cell's receptive field blends entities before the local read can separate them. Predictor
still ties identity on the ball slot. Specialization not diagonal → rollout not measured yet
(per protocol). Next lever: **higher-resolution feature map** (less CNN downsampling, e.g.
~21×21, or sample earlier conv features) so the local read is actually local; re-check the
specialization matrix on random data, then ball-slot identity, then rollout. τ knob + per-slot
eval + first-class off-diagonal gate are built (`jepa/phaseb.py`, `jepa/phaseb_eval.py`).
NOTE: specialization metrics MUST use random-policy data (paddle-tracks-ball confound).

## Phase A (prior)
**Phase A — latent validity: PARTIAL (PHASE_A_REPORT.md).** Encoder-side fix succeeded;
predictor-side did not (static-swamping). Root cause of the residual collapse: the unsupervised
binder sits at a constant-attention fixed point variance-reg can't escape (vanishing gradient).

Phase A outcome (2026-06-09, `jepa/entity_jepa_phaseA.pt`, 2000 steps):
- ✅ Blob-track motion sensor: corr(φ, true ball disp) = 0.98 (flow was −0.02). Sensor is
  swappable; flow was just the wrong front-end for a tiny textureless ball.
- ✅ Encoder non-lazy: corr(‖Δz‖,φ)=0.94 (L_rate), velocity-from-dynamics 0.50 (= CNN ceiling,
  best ever; v3-lazy was 0.22), position 0.80. 2-step predictor window in place.
- ❌ Predictor = identity: inv_pred 0.00142 > inv_identity 4e-6 (≈1e-5 of target_var 0.547).
  The ball-motion signal is real but a tiny fraction of latent magnitude → swamped by the
  static component → predictor can't beat "copy forward". Rollout rel-MSE 0.00 is a MISLEADING
  artifact of this imbalance (static dominates the denominator). emb_std 0.75 (<gate). L_auto
  failed (increments not persistent, a≈0) — same root cause.
- Next: supervise the INCREMENT Δz (or per-dim temporal whitening) so the dynamic component
  isn't dominated; if that doesn't make the predictor beat identity, bring the Phase-B
  conditional-slot scaffold forward (per-slot prediction removes static-swamping).

### Phase-A diagnostics (2026-06-09) — root cause: REPRESENTATIONAL binder collapse
- **`emb_std` was masking a collapse.** Pooled std over (B·K,d) = 0.74, but the split is
  within-slot 0.002 / between-slot 0.74: the slots are ~constant across inputs (attention is
  input-invariant, attn-std 1e-4). The position/velocity "wins" live in a 0.002-std subspace
  the probe's standardization amplifies. VICReg was satisfied by fixed between-slot offsets.
- **Per-slot variance can't fix it** (vanishing gradient: ∂var/∂z_i = 2(z_i−z̄)/n ≈ 0 at the
  collapsed point — variance reg cannot escape a constant representation).
- **predict-Δz + temporal whitening + zero-init residual predictor (the diagnostic):**
  representation collapsed FURTHER (within-slot std → 0.000); the whitened-Δz loss is trivially
  satisfied by a collapsed rep. VERDICT: **representational, not loss-formulation.**
- **Conclusion:** the unsupervised tiled binder sits at/near a constant-slot collapse that no
  loss reweighting escapes. This IS the entity-centric thesis's motivating problem. The
  structural unblock is **Phase B — conditional-slot scaffold** (seed slots from the sim's
  true positions, which forces input-dependent slots and breaks the collapse). Proceed there;
  measure the predictor PER-SLOT (ball slot), not whole-latent.

## Validated facts
- **Sim** deterministic, tested (13/13); exposes exact true state (ball/paddle/bricks/events).
- **No collapse** (`emb_std`≈1.0) reproducibly.
- **Position** linearly identifiable from slots: best 0.87 lin / 0.96 mlp (model `entity_jepa_pred.pt`).
- **Velocity** is a *trajectory* quantity: ~0.15 from a single slot, **0.48 from two consecutive
  slot-sets** (= CNN ceiling 0.46). Probe it from slot dynamics, never one slot.
- **Object binding NOT solved** — slots tile space (vertical strips), confirmed by `viz_slots`.
  Position decodability is NOT evidence of binding (a partition decodes position for free).
- **Latent-validity findings (Phase A precursors):**
  - `lam_inv=0` (pixel-only prediction) ⇒ predicted latents drift off-manifold and compound
    (rel-MSE k1 0.37→k5 3.76). Can't roll/plan in latent space.
  - recon-on-z0 + stop-grad latent align (no pixel-future term) ⇒ **lazy** (model `v3`):
    pos 0.59, vel-dyn 0.22, slot-difference carries no velocity. Recon-on-z0 alone does NOT
    beat the lazy optimum of latent alignment.
  - Grounded future-**pixel** prediction (`lam_pred`, model `entity_jepa_pred.pt`) ⇒ non-lazy
    (vel-dyn 0.48, pos 0.87) but off-manifold. It is the empirically-proven anti-laziness lever.

## Precondition result (2026-06-09): optical-flow oracle FAILS for the ball
Farneback dense flow validated against true displacement:
- `corr(flow, paddle disp) = 0.64` (works for big smooth object)
- `corr(flow, ball disp)  = -0.02` (blind to the 2px textureless fast ball)
Root cause: ball smaller than its inter-frame displacement + no texture ⇒ brightness-constancy
broken ⇒ no dense-flow method (incl. RAFT) can reliably track it. So `L_rate`/`L_auto` cannot
use optical flow as the motion gate in this sim.

## Open decisions
- **Phase-A anti-laziness motion signal** (flow oracle dead). Options: (a) grounded future-pixel
  prediction `lam_pred` [proven, no oracle]; (b) privileged φ = true ball+paddle displacement as
  the `L_rate` gate [keeps the spec's regularizer; training-only scaffold like Phase-B]; (c) RAFT
  [spec fallback; likely same failure]. **Awaiting user choice.**
- Predictor input window must be ≥2 timesteps (velocity lives in slot differences) — to implement
  in whichever path is chosen.

## Open problems (the thesis)
- **A**: does the entity world model work given valid latent dynamics + clean slots? (Phases A→B)
- **B**: can binding emerge unsupervised? (Phase C; scoped open problem)

## Key checkpoints
- `jepa/entity_jepa_pred.pt` — best representation so far (pos 0.87, vel-dyn 0.48), off-manifold.
- `jepa/entity_jepa_v3.pt` — lazy (kept as the negative control).

## RUNG 2 — CLOSE-OUT VERIFIED (2026-06-14, main session)
Deployed Breakout pipeline is now FULLY pixels-only. De-privileged the last sim read (initial occupancy O):
`gen2_field_init.PixelFieldInit` decodes O from the conv1 residual at the pixels-derived keypoints —
**bal-acc 0.998/F1 0.999**. Closed-loop clearing-rate **12.1±0.7 b/1k-tk == sim-O baseline (in band, no
regression)**. Audit-after-INFERENCE **CLEAN (0 blocking)**. BFO brick field **ENCODED+USED**. Caveat: the
occupancy decoder is fit offline vs the true grid (TRAIN-role readout, same posture as every readout);
deployed infer_O is pixels-only. → **RUNG 2 effectively DONE** (modulo that judgement call). See
`RUNG2_CLOSEOUT_REPORT.md`.
