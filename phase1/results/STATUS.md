# STATUS — Entity-Centric JEPA World Model

_Living doc; current phase, validated facts, open problems. Updated 2026-06-09._

## Current phase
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
