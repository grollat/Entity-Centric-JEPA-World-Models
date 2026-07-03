# Portability LEDGER — every forced model/training-path change, with the generality test

The test for each row (from `PHASE3_COMBAT_PLAN.md`): **"would this same code train Space Invaders unchanged?"**
A change is allowed only if it is a GAME-GENERAL mechanism (no per-game template, pixel-value/threshold constant,
named axis, or hard-coded count). Game-specific code is permitted ONLY in probing/testing phases, never in the
model/training path. Rows are append-only.

| # | change | from → to | phase | game-general? | Space-Invaders-unchanged? |
|---|---|---|---|---|---|
| 1 | Seed channel | motion-only (C0) → configurable C0–C3, base **C2** (self-motion) | P2 adopt | yes — objectness scores from motion/feature-peak/microsaccade, no pixel values | yes — same scorer, any sprite |
| 2 | Action→effector slot | broadcast to all slots → routed to the DISCOVERED-effector slot (slot0) | P2 | yes — effector found by action-correlation, not by index/position | yes |
| 3 | Separation gate | diagonal binding-R² → **decorrelated off-diagonal gap** (diag − best off-diag ≥ 0.30) | P2 | yes — eval-only metric, no game terms | yes (eval-only) |
| 4 | Slot allocation | (deferred) fixed-count → variable "bind the present movers" | P3 | pending | pending |
| 5 | **Agency detector** | **action→displacement → action→(translation, curl)** | **P3** | **yes — first-order-flow (MST/MSTd vorticity); curl operator, no template/pixel-value mask; reduces to displacement when ω≈0 (zero-variance guard)** | **yes — any rigid rotator; a translation-only effector (paddle) is unaffected, proven 100% on Pong/Breakout** |
| 6 | Motion-coherence localizer | single-point salience → common-fate moving-region centroid | P3 | yes — motion floor (not pixel value), no template | yes — but NOT adopted as sole localizer (see below) |
| 7 | Fused localizer | motion-only → motion⊕appearance by per-track CHANNEL CONSISTENCY (vel-scaled gate) | P3 | yes — consistency/Mahalanobis, no game constant | yes — restores still/slow (Pong paddle 0.2px) AND clutter movers |
| 8 | Multi-object tracker = variable-count | first-cut tracker → CV-predict + gated Hungarian + spawn/kill + coast | P3 | yes — spawn/kill IS the variable-count slot de/allocator (shells), no template | localization yes; IDENTITY of identical objects NO (see below) |

| 9 | Orientation-agency channel | action→(translation) → action→(translation, **Δθ**) via pixel shape-moments | P3 | yes — moments axis, no template; reduces to translation where ω≈0 | yes — BUT mixed-play needs a FOVEATED motion-masked read (see below) |
| 10 | Soft belief-routed action | hard `effector_slot` → soft `route` = P(slot=player)·action | P3 | yes — backward-compat (route=one-hot ≡ effector_slot, phase-1 safe); belief from observed agency | yes — strict generalization; one-hot where belief confident |
| 11 | Orientation in slot STATE | position-only slot → +pose tensor o=[m20−m02,2m11] (foveated motion-masked) | P3 | yes — `bind_cond(ori=)` backward-compat (ori=None ≡ original, phase-1 safe); generic moment tensor | yes — additive, near-zero for axis-aligned games |

| 12 | Proto-object orientation window | frame-diff motion bbox → seeded contour-bounded region-grow (whole figure) | P3 | yes — object-based attention; similarity-bandwidth + edges, no value template | yes — "attend to a moving point, spread to fill its figure" |

| 13 | Whole-tank-in-frame clamp | clamp centre to tank/2 → to full barrel reach (1.30·tank + margin) | P3 sim fix | yes — geometry, no model code | yes (any game with extended sprites) |
| 14 | End-to-end agency (no oracle) | oracle routing (diagnostic) → deployed soft belief on the clean read | P3 | yes — belief from observed action↔(translation,Δθ), no per-game cue | yes |
| 15 | **Orientation HEAD (action→Δo)** | onset-weighted SHARED predictor (fails, β-sweep 0/4) → **dedicated head** Δo = CV + f(o_cur, route·action) | P3 build-7 | yes — `predict_ori`, off by default `ori_head=False` (phase-1 bit-identical, max\|Δ\|=0.0); residual→0 ⇒ reduces to CV | yes — additive; ori≈0 games emit ~0 |
| 16 | **CV-baseline relational predictor** | predictor returns increment → returns **cv + residual** (cv=z_t−z_{t-1}, residual zero-init) | P3 build-8 | yes — `cv_baseline`, off by default (phase-1 bit-identical); general deviation-from-CV reparam | yes — additive, any game |
| 17 | **Orientation SUB-CHANNEL (head owns it)** | ori added via `ori_mlp` (entangled) → reserved **last 2 slot dims** = o-tensor; head WRITES, predictor READS-not-writes | P3 build-9 | yes — `ori_subchannel`, off by default (phase-1 bit-identical); read orientation directly (no readout-differencing) | yes — additive; ori≈0 games emit ~0 |

## Notes on row 17 (Combat build-9: head owns the slot's orientation — write-back works, feed-forward prize REFUTED)
- **Pre-registered question:** feed the head's orientation INTO the slot (head owns a dedicated sub-channel: last
  2 dims = o-tensor; predictor reads-but-doesn't-write them) so (Stage 1) rollout orientation stays accurate and
  (Stage 2) the predictor predicts POSITION with a clean heading. Trained end-to-end, scheduled sampling, eval at
  the TRAINING stride (stride-3, turn-spanning — fixing the Stage-0 1-frame confound). `combat_subchannel.py`,
  `_model_subchan`, `entity_jepa_combat_subchan.pt`, `results/combat_headslot.npz`.
- **Stage 1 — WORKS:** orientation rollout cos +0.96/+0.87/+0.84/+0.84 (h=1..4), ties CV (+0.97/+0.87/+0.84/+0.83),
  does NOT degrade — fixes build-8's rollout degradation. The sub-channel (orientation read DIRECTLY, never by
  differencing a readout) is the clean home for in-slot orientation. (But nothing currently consumes it ⇒ tidy,
  no prediction payoff yet.)
- **Stage 2 — feed-forward prize REFUTED (decisive):** heading-AWARE vs heading-BLIND (orientation dims zeroed in
  the predictor input) position rollout are **bit-identical** (30.9/31.1/31.3/31.5px both) ⇒ the predictor assigns
  ZERO weight to heading for position. A model *built and trained* to use heading still ignores it — the frozen
  Stage-0 Δ=0.0 was correct, now confirmed at proper stride with a clean ablation. Two converging reasons: (1)
  position is near-perfectly CV-predictable (CV 0–6px vs model 31px) so the predictor needs nothing extra; (2) the
  o-tensor is mod-π (axis, not full heading) — can't disambiguate drive direction. Pre-registered decision: SKIP
  the feed-forward; ship Stage 1 only.
- **Secondary finding (reconfirms the capstone residual):** model POSITION rollout 31px ≫ CV ~0–6px → the
  scene-prediction ceiling is the slot→position READOUT (slot-precision), NOT orientation; orientation-coupling
  does nothing for it. **build-7's head remains the operative orientation solution.** No-reg: phase-1 bit-identical
  (all three rows behind default-False flags).

## Notes on row 16 (Combat build-8: can the RELATIONAL predictor replace the head? — NO, but the reason is precise)
- **Pre-registered test:** keep orientation IN the slot (relational, so world-caused rotation isn't excluded),
  bake a CV baseline into the predictor (row 16) + onset-action-indicator weighting (now SAFE — CV nails smooth
  frames), NO head. Does relational-alone match build-7's head (+0.55, 4/4)? `combat_orientation_general.py`,
  `_model_general` (cv_baseline=True, ori_head=False), `results/combat_general_ori.{txt,npz}`.
- **RESULT — relational-alone does NOT match the head (fails all 3 positive gates):** onset +0.07..+0.18 (beats
  CV's SIGN on 4/4, so the action signal IS weakly present, but ≪ head +0.55); aggregate +0.03..+0.10 (LOSES CV
  +0.83..+0.87); rollout cos +0.81..+0.82 (LOSES CV +0.92..+1.00). ⇒ pre-registered decision: **KEEP the head as
  an additive efference-copy module**; the relational predictor can't carry orientation PREDICTION.
- **WHY (the diagnostic, not a collapse):** o-perception is FINE — cos(decode(z_t), pixel_o[t]) = **0.72**, player
  slot std 0.33 (NOT the build-3 collapse). The failure is that predicting Δo means DIFFERENCING two noisy slot→o
  readouts (each cos 0.72 to truth) and the true Δo is tiny (~0.06·NORM_A) → the difference is SWAMPED by readout
  noise. This is the project's oldest lesson ("velocity is a fragile difference of nearly-equal slots") reborn for
  orientation. The head wins by reading the CURRENT pixel-o DIRECTLY (clean) and emitting Δo as a learned map — no
  predict-slot-then-decode-difference round trip.
- **Combat-specific note:** in a top-down tank game rotation IS action-caused (no contact-torque), so the head's
  "self-caused" framing is appropriate here, not an over-assumption; the world-caused concern is hypothetical for
  this game. CV-baseline (row 16) stays banked off-by-default for a future game that DOES have world-caused
  rotation. No-regression: phase-1 bit-identical holds (both rows behind default-False flags).

## Notes on row 15 (Combat build-7: the rotation-onset capability — SOLVED)
- **The gap was structural, not a tuning knob.** A β-sweep of the onset-weighted loss on the SHARED relational
  predictor (β∈{10,20,30,50}) found no balance: re-evaluated with a hardened readout across 4 disjoint seed
  bands, "beats CV both (onset+aggregate)" held on **0/4** (β=20's apparent win was a one-band fluke on an
  ill-conditioned readout). Reweighting one predictor pathway cannot serve smooth Δo-extrapolation AND
  action-driven onset at once. `combat_beta_sweep.py`, `combat_beta20_robust.py`.
- **Fix = decoupled head.** `predict_ori(o_cur, action, route, do_prev)` predicts Δo DIRECTLY as CV + an
  action-driven residual. Matches the physics: o=NORM_A·[cos2θ,sin2θ] ⇒ a heading change δθ rotates o by 2δθ ⇒
  Δo=(R(2δθ)−I)·o_cur, an action-conditioned LINEAR map on o_cur — unreadable from near-zero pre-onset dynamics,
  trivial from the action. Trained on PIXEL o (no oracle ⇒ live-capture-portable). Action gated by belief route
  (only the player slot turns; opponent rotation isn't predictable from OUR action).
- **Phase-1 regression PASS:** head behind default-False flag; `bind_cond` & `predictor` bit-identical
  (max|Δ|=0.0) with the head present. `combat_head_regression.py`.
- **Result (o-tensor Δo-direction cosine, NO slot readout, 4 disjoint bands):** at turn-ONSET the head scores
  **+0.54..+0.57** while CV points WRONG (−0.25..−0.01) — robust on **4/4** bands. This is the foundational
  capability (anticipate action-driven rotation onset) that builds 1–6 and the capstone's confounded metric
  (0.345 vs 0.343) could not show. The earlier capstone "orientation does NOT beat CV at onset" is SUPERSEDED.
- **Deployable combiner (pixels-only, no oracle):** CV for smooth momentum, head OVERRIDE at onset when
  ‖head‖ > 3·‖CV‖. Beats CV on onset on **4/4** bands; on aggregate it MATCHES CV within ~0.02 on 3/4 bands
  (band 12000 ~0.11 below). No gate makes the combiner strictly dominate CV on aggregate — expected, since 1-step
  CV is near-oracle on smooth frames (copies last-observed motion); the win is recovering ≈CV smooth performance
  while fixing CV's structural onset blindness. The metric where the head should pull clearly ahead is multi-step
  ROLLOUT (no "next CV" to copy) — the worthwhile follow-up. `combat_orientation_head.py`,
  `entity_jepa_combat_head.pt`, `results/combat_head_eval.txt`.

## Notes on rows 13–14 (Combat build-6: agency end-to-end, no oracle)
- **Game bug fixed (row 13):** the barrel (1.30·tank from centre) crossed the frame because the centre was clamped
  only to tank/2; now clamp to the full reach + margin (0/4800 border-touch frames; sim tests pass). Combat
  trajectories change slightly → builds 1–5 numbers predate it (conclusions hold; the read is cleaner now).
- **No-oracle agency gate PASSES (row 14):** orientation-pred TRUE 0.159 ≪ NOOP 0.281 (margin 0.122 ≈ oracle 0.094),
  deployed soft belief, no per-game cue ⇒ Combat agency works end-to-end in-thesis. Belief is 97% at true positions
  but 50% at the seed slots (fused tracker identity 66% stable) — accurate on the TURN frames that matter, hence
  the pass. Caveat: predictor uses the action but doesn't yet beat CV on absolute orientation (dynamics-quality).
  Residual = tracker IDENTITY (the last factor; costs scene ~0 per swap-cost; a clean-read belief re-ID is the
  tractable sharpener). Remaining: capstone separation/rollout gate. `combat_agency_endtoend.py`, `entity_jepa_combat_e2e.pt`.
- **CAPSTONE (full scene gate) — does NOT close Combat (agency gate was necessary, not sufficient):** separation
  still ENTANGLED (tank gap +0.06 / opp +0.11, need ≥0.30); scene rollout poor + belief-dependent (60 vs 78px);
  orientation does NOT beat CV even at turn-onset (0.345 vs 0.343). Combat NOT the bound N=3 — limited by tracker
  IDENTITY (66%) + prediction QUALITY (orientation≈CV, the slot-precision ceiling), neither observability. Options:
  build-7 belief-driven re-ID on the clean cue, or Space Invaders for a clean N=3. `combat_capstone.py`, `results/combat_capstone.npz`.

## Notes on row 12 (Combat build-5: isolate the agency floor) — REVERSES build-4; agency is LEARNABLE
- **Build-4's "observability floor" was a WINDOWING bug.** Its moment support (frame-diff bbox) dropped the barrel
  during translation → noisy θ. Fix = proto-object region-grow (LOCATE+DELIMIT): barrel-vec tracks heading 4–5°
  straight&turning (build-4: 20°), no collapse.
- **Per-step ceiling +0.59 (moments, SNR 23×) ⇒ NOT observability.** The signal is learnable; barrel-vec's +0.11
  was 360° sign-flips (use moments for Δθ). Sprite bump NOT licensed.
- **Oracle-routed retrain on the clean read: agency LEARNED** — orientation-pred true 0.131 < NOOP 0.225 (build-4:
  0.160≈0.161). Floor was the broken window + 66% belief-routing dilution, both tractable.
- **Next (build-6): proto-object read + STRONGER belief, re-gate WITHOUT oracle.** Combat is revived as tractable.
  `combat_agency_floor.py`, `entity_jepa_combat_oracle.pt`, `results/combat_agency_floor*.npz`.

## Notes on row 11 (Combat build-4: pose-aware state) — readout FIXED, agency gate FAILS
- **WIN:** orientation-in-state raised slot batch-variance 0.001→0.20 (stable, no collapse) → fixes build-3's
  readout ill-conditioning / rollout blowup; o-readout beats CV (model perceives orientation). Prereq for the aiming arc.
- **FAIL (decisive gate):** action does NOT drive Δθ in-model — orientation-prediction TRUE≈NOOP (0.160 vs 0.161).
  Even with a strong conditioned orientation state, the model extrapolates orientation but won't condition it on the
  action. Residual precisely isolated = agency-LEARNING from a low-SNR action effect (rotate-in-place of a 5px sprite,
  + soft 66% routing), NOT perception/identity/readout (all addressed). `models.py` ori change kept (phase-1 safe).
- **Transferable:** agency-conditioning is learnable only when the action's effect on OBSERVABLE state is high-SNR.
  Space Invaders' effector translates (high-SNR) ⇒ clean N=3. Combat's rotate-in-place agency = deep research residual.
  `entity_jepa_combat_pose.pt`, `combat_orientation_state.py`, `results/combat_orientation_state.npz`.

## Notes on row 10 (Combat build-3: redundancy — soft identity + belief-routed action)
- **Mechanism BUILT & phase-1 safe:** `RelationalPredictor.forward(route=...)` injects the action ∝ P(slot=player);
  route=one-hot ≡ the old `effector_slot` (max diff 0.0), base Breakout model loads+predicts unchanged. Soft belief
  P(slot=player) from observed action↔(translation, 2× foveated Δθ); mean max-P 0.66.
- **Agency-use NOT demonstrated (the spec's named off-ramp, not a redundancy failure):** the decisive position-space
  gate is UNMEASURABLE — combat seed-bound slots are low-variance (ss 0.001–0.006) → ill-conditioned slot→position
  readout → rollout blows up (2000–6000px). Slot-space proxy: belief-routing ≈ hard-routing (both ~30% action-use)
  — soft routing didn't improve agency. Root cause is REPRESENTATIONAL/action-conditioning (rotate-in-place ~0
  position effect + small noisy translation signal + low-variance slots), independent of routing scheme.
- **Kept:** the soft-routing `models.py` change (banked, backward-compatible, useful for any belief-routed game).
  **Combat open problem is now a state-code/action-signal representation issue, not identity.** N=3 → Space Invaders.
  `entity_jepa_combat_redund.pt`, `combat_redundancy.py`.

## Notes on row 9 (Combat build-2: orientation-based agency-identity — STAGE-0 GATE, crossing mechanism NOT built)
- **Rotation observability (precheck) PASS**, but **Stage-0 mixed-play gate** shows the Δθ↔action descriptor holds
  at native 5px ONLY for rotation-in-place. Under translation the moving window is wall-dominated → fixed-window
  Δθ↔action collapses +0.77(solo)→+0.21; centroid-register +0.02.
- A **motion-mask** (isolate the tank from static walls by its motion, then moments) is translation-robust and
  recovers +0.64 — but **only with FOVEATION** (finer-than-5px patch); at native 5px +0.36 with NO rotation/
  translation separation (rotate |Δθ| 15.5° ≈ control 15.6°). So row 9 is viable only with a foveated orientation
  channel (active-vision primitive, game-general, parallel to the 84 conv stack — like the adopted C2 microsaccade).
- **Pre-committed STOP:** crossing mechanism NOT built (don't build on a descriptor failing at native 5px). Pending
  an architecture decision: adopt foveation → build the crossing mechanism; else Space Invaders for N=3.
  `results/combat_orientation_agency.npz`, `COMBAT_ROTATION_OBSERVABILITY_REPORT.md`.
- **Stage-0b foveation sweep (resolution × estimator) quantifies it:** no estimator clears native 5px; moments wins
  (barrel-vector dead at every resolution); **minimum viable = 2× (~10px), moments** (corr +0.55, rotation 11.5° ≫
  control 2.0°; knee at 2×). So row 9 needs MODEST 2× foveation — a number, not a leap.
  `COMBAT_FOVEATION_SWEEP_REPORT.md`, `results/combat_foveation_sweep.npz`.
- **Stage-1 (built, decisive crossing test) — FAILS:** the 2× foveated motion-masked Δθ↔action descriptor anchors
  the player at only **66%** at decorrelated crossing-exits (vs 56% baseline, chance 50%; below the 75% bar; degrades
  with recovery time; longer windows worse), and ~chance on a tracking enemy. Binder NOT retrained. Residual:
  orientation OBSERVABILITY ≠ crossing IDENTITY — per-crossing the agency cue is too weak to re-ID indistinguishable
  targets. Row 9 does NOT close Combat. **THIRD confirmation** identical-object identity is the irreducible blocker →
  **Space Invaders for N=3**; Combat re-ID = research problem (learned appearance embeddings, out of thesis scope).
- **SWAP-COST REFRAME (the gate before re-ID) overturns "identity is the blocker":** the consumer is the rollout,
  not the label. Scene prediction is EXACTLY permutation-equivariant (residual 0.0000 — attention core + action at
  one slot), so a swap costs **zero** for scene prediction by construction; swap-vs-oracle rollout gap ≈0 at all
  horizons, transient, recovers. Caveat: this predictor under-uses the action (trained on the 56%-correct seed →
  ignores agency; true-action≈NOOP 1.83px), so empirical action-routing cost ~0 is partly because the action is
  inert — but the cost is bounded by the action's position effect (rotation in-place≈0; translation~2px/f,
  transient) regardless. ⇒ **REDUNDANCY (soft identity + label-invariant prediction + agency recovery) is the
  in-thesis solve**, NOT appearance re-ID. Soft-routing also restores the agency signal the hard-swap seed
  destroyed. Identity was never load-bearing for scene prediction. `results/combat_swap_cost.npz`.

## Notes on rows 7–8 (Combat build-1: fused localizer + real tracker → binding milestone)
- **Fusion (row 7) WORKS:** trust the appearance keypoint where it agrees with the track's CV prediction (clean →
  sub-pixel), else motion (clutter); gate scales with speed. Fixed the still/slow no-regression that motion-only
  broke (Pong paddle 2.9→**0.2px**). One documented caveat: Pong fast ball 3.8 vs 1.7 (correlated-entity
  correspondence, on a CLOSED game). Per-frame Combat localization SOLVED: tank 0.37×, opp 0.48× patch.
- **Tracker (row 8): localization yes, IDENTITY no — the residual.** The binder needs two STABLE per-episode slot
  trajectories; only 2/8 episodes deliver both tank slots <1× (rest 40–66px off). Two IDENTICAL crossing tanks +
  clutter-spawned spurious mover-tracks break fixed-slot identity (swap-through-crossing 53→35%, not solved).
- **Milestone gate FAIL (ENTANGLED):** retrained binder (frozen arch, 2000 steps) on the fused+tracked seed →
  tank gap +0.128 / opponent gap −0.089, BOTH ENTANGLED. Binding fails because the seed identity is unstable, NOT
  because localization or fusion failed. Residual = robust multi-object IDENTITY of indistinguishable targets
  (appearance re-ID / MOT through crossings) — a research problem. **Recommendation: Space Invaders for N=3**
  (distinct, non-crossing entities → identity trivial). `results/combat_fused_localizer.npz`, `combat_gbind_fused.npz`.

## Notes on row 6 (segmentation-lite, motion-coherence front-end) — NOT ADOPTED as a replacement
- **Stage 0 PASS:** motion-centroid localizes a MOVING tank at 0.38–0.47× conv-patch in maze clutter (~3× better
  than the refuted appearance fixes), because static walls don't move and drop out of the moving mask.
- **Stage 1 convergence PARTIALLY REFUTED — gate failed, binder NOT retrained:**
  - identity/swap lifts (53%→20%) ✓; but **agency does NOT follow** — action→curl stays ~0.024 even with the
    centroid on the tank (true ceiling only 0.082); agency is **motion-SNR-limited at 5px**, not localization-bound.
  - **no-regression FAILS:** motion-coherence regresses Pong/Breakout still/slow entities (paddle 2.9 vs 0.2px) —
    it cannot localize a still object. Motion and appearance are **complementary (magno/parvo)** → a deployable
    front-end must FUSE them, not replace the appearance detector. Adopting motion-only would break CLOSED games.
- **Status:** banked as a clutter-immune localizer for MOVERS; a full front-end needs motion⊕appearance fusion +
  a real persistence/multi-object tracker (my first-cut tracker degrades 3px→11.8px). Combat's blockers do not
  share one root cause. **Recommended pivot: Space Invaders for the N=3 generalization result** (larger sprites,
  no rotation, working appearance detector). `results/combat_segmentation_precheck.npz`, `..._gates.npz`.

## Notes on row 5 (agency = action→first-order-flow)
- **Why forced:** a rotate-in-place effector (Combat tank) has net translation ≈ 0 → action→displacement R²≈0.005
  → effector ID stuck at ~56% (chance). Curl (vorticity of local optic flow) is the orientation-change signal
  the displacement detector is blind to.
- **Strict generalization, not a special case:** the translation block IS the old detector verbatim; the curl
  block only adds; a constant (ω≈0) curl scores R²=0 via the zero-variance guard ⇒ the ranking is identical to
  the old detector where rotation is absent. No-regression gate: Pong & Breakout paddle-hit stay **100%**.
- **Status: banked but localization-gated.** Across 8 seeds, action→flow lifts Combat effector-hit to 66%±15%
  vs 54%±14% (displacement), but seed-noisy — the curl signal degrades from R²=0.125 (true-centred, the rotation
  probe) to ~0.042 read at the seed-limited keypoint. The mechanism is general and safe to keep; its Combat
  payoff is throttled by the unsolved localization (segmentation-lite). Curl **magnitude** as a predictor pose
  state is NOT wired (SNR-deferred). `results/combat_agency_flow.npz`, `results/combat_rotation_probe.npz`.

## Notes on the PERCEPTION FRONT-END UNIFICATION attempt (per-game seed scaffold — TESTED, FAIL; 2026-06-22)
The one remaining per-game scaffold in perception is **selection-by-game** of the seed front-end (learned
Transporter for fixed-count Breakout/Pong vs explicit blob-MOT for variable-count Combat). Selecting on game
IDENTITY violates the bar. Tested whether ONE self-calibrated `FusedFrontEnd` (magno⊕parvo, variable-count,
zero per-game constants) replaces it — generalizing rows 6–8 (fused localizer + variable-count tracker) to all
three games. **NOT ADOPTED — FAIL at Breakout binding.**
- **Constants → calibration (would-train-Space-Invaders-unchanged):** θ_bg adaptive Otsu + temporal-median
  static-field subtraction (any # of field levels); θ_d=0.3·θ_bg; ρ=1-D 2-means valley; gate=gate_c·p90(motion);
  residual knobs by cross-game ES on a LABEL-FREE downstream objective, **Breakout held out**. Zero per-game branch.
- **What unifies:** perception COVERAGE — Combat tanks 81→99%, Breakout ball-in-slots 97% (parvo + static-field).
- **What fails:** binding PRECISION/ASSOCIATION — fused Breakout ball-slot→ball R² **+0.49** vs +1.00 (Transporter
  AND a precise blob). Oracle-identity recovers +1.00 ⇒ the loss is identity CHURN, not centroid precision; but a
  self-contained persistence-keyed identity-pin can't capture it (3 impls, all <+0.49) — the wall is robust DATA
  ASSOCIATION through bounces/clutter (true state or a LEARNED tracker, not a persistence threshold). Combat shells
  also don't recover (69% vs 88%; downstream-cheap ⇒ label-free objective won't pressure them).
- **Verdict:** per-game seed STANDS; descaffolding ladder NOT closed. The one-mechanism path is a LEARNED
  variable-count tracker (learned re-id), the deferred differentiable build (collapse risk). `fused_frontend.py`,
  `fused_frontend_optimize.py`, `fused_gate1_breakout.py`, `PERCEPTION_FRONTEND_UNIFICATION_REPORT.md`.

## Evidence package (2026-06-25) — paper-ready figures + measurements manifest
- **Location:** `results/` — `figures/` (27 PNG+PDF, one `plotstyle.py`), `MEASUREMENTS.csv`/`.md` (77 rows,
  single source of truth: property/game/metric/value/baseline/source/figure/section/status), `FIGURE_INDEX.md`
  (28 figures, 12 headline, captions+sections). Regenerate: `evidence.py` → `make_figures.py` + `make_qualitative.py`
  (needs `PYTORCH_ENABLE_MPS_FALLBACK=1`) → `make_index.py`.
- **Coverage:** Part A (front-end) 15 figs, Part B (world model) 6, Part C (corrigibility) 2, architecture 1.
  50 numbers reused from reports/npz, 27 from fresh runs this session. Only gap: B7 BFO scorecards = TABLES
  (in MEASUREMENTS + `BFO_SCORECARD_*.md`), not plots.

## Notes on SI GATE 4/5 (perception-only learned controller) — FAILED at first gate; perceived-velocity wall (2026-06-30)
- **No model/training-path change** (controller + probing phase, so no ledger row). `phase4/si_policy.py`,
  `phase4/GATE45_PERCEPTION_ONLY_CONTROLLER.md`.
- Goal: replace the analytic leading intercept + hand dodge with a LEARNED perception-only policy (action inferred
  from V, AWR). GATE 5 grep-clean PASS; GATE 4(a) acts PASS; (b) leading + (c) plays FAIL — learned 0% won vs
  random 35%, got-hit 92%.
- 5-probe re-diagnosis localizes the wall to UNRELIABLE PERCEIVED VELOCITY of fast movers (proposer association
  breaks on the bomb → only 22% register descending), NOT the AWR objective: BC-of-optimistic dies identically
  (0%/95%), wide raw top-K state too (0%/92%), and a LOOSE perception-matched teacher wins 92% oracle but
  BC-of-loose from perception dies 0%/100%. Detection (91%) and coarse value (0.91 AUC) are fine; per-step threat
  MOTION is not. Geometric 100% rides on oracle-precise pos+vel+TTI.
- Same root as the deferred LEARNED-TRACKER problem (temporal identity/velocity) surfacing in control. Forks: (B)
  feed GATE-1 counterfactual-reward threat (world-model rollout, 81% perceived) as the threat channel; (A) fix the
  perceived velocity estimator; (C) lean close as honest negative (SI Section-1 = perception+world-model+value).
