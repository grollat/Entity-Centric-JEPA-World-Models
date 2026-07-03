# Research Log — Entity-Centric JEPA World Model on Breakout

Complete chronological record of **every research path taken**, the result, the lesson, and the
artifact (plot / checkpoint / report) for each — for writing the paper. Methodology throughout:
each lever gated by a cheap diagnostic; negative results treated as *localizations*, not failures.

Artifacts: plots in `results/plots/` (and `data/`); checkpoints in `jepa/*.pt`; phase reports
`PHASE_A_REPORT.md`, `PHASE_B_REPORT.md`, `G1a_ACTION_PADDLE_REPORT.md`; living state `STATUS.md`.

---

## I. Foundation — deterministic Breakout sim (data engine)
- Built a pure-numpy deterministic Breakout (`breakout_sim/`): swept collision (no tunnelling),
  angle-on-paddle reflection, brick grid, lives, events. 13/13 physics+determinism tests pass.
- **Why custom, not ALE:** exact privileged true state for free (probe labels, slot-binding eval),
  bitwise-replayable (seed+action-trace → tiny records), configurable entity count.
- Data: 30 `TrackingPolicy` (expert) + 20 `RandomPolicy` (coverage) episodes; records ~2KB each.
- Artifact: `results/plots/sample_strip.png` (human RGB + 84×84 model view).

## II. Entity-JEPA Phase 1/3 — collapse + the velocity probing artifact
- **Phase 1 (no collapse) ✅** — VICReg, `emb_std`≈1.0; `align` decreasing. Ckpt `entity_jepa_pred.pt` lineage.
- **Phase 3 probe — first trap:** position linearly identifiable (0.87) but velocity ~0 from a single
  slot. **Resolution: velocity is a *temporal* quantity** — recoverable from slot *dynamics* (two
  consecutive slot-sets) at 0.48 = the CNN ceiling. The "missing velocity" was a probing artifact.
  → LESSON: probe velocity from slot dynamics, never one frozen slot.
- **Slot-mask discovery (`results/plots/slot_masks.png`):** the slots learned a **spatial tiling**
  (vertical strips), NOT objects — yet position decoded well. → LESSON: **binding is judged by masks,
  not position decodability** (a partition decodes position for free). This set up Phases A/B.

## III. Phase A — latent validity (PARTIAL; `PHASE_A_REPORT.md`)
Chronology of levers and what each localized:
1. **Motion-weighted decoder + k-step horizon** (`entity_jepa_recon.pt`): introduced a spatial-broadcast
   decoder reconstructing the 4-stack + k-step prediction. Identity-baseline showed the latent went
   *more* temporally static → **k-step self-target AMPLIFIES laziness** (constant latent predicts
   constant). → LESSON: VICReg blocks *spatial* collapse, not *temporal*.
2. **Motion-mass quantified:** at motion_weight 20 the ball is 4.9% of recon loss (static wall
   dominates). Needed ~500 for ~55%. Artifact reasoning in `PHASE_A_REPORT.md`.
3. **Optical-flow temporal regularizer — precondition FAILED:** Farneback flow corr with true ball
   displacement = **−0.02** (works for the paddle 0.64). Root: a ~2px textureless ball jumping > its
   size breaks brightness-constancy. → swapped to a **blob-track** motion sensor (corr **0.98**).
   → LESSON: the regularizer consumes an abstract motion-rate; the *sensor* is swappable. (`jepa/motion.py`)
4. **recon (motion×500, strided) ‖ grounded prediction** (`entity_jepa_reconV2.pt`, `_pred.pt`):
   recon grounds *position* but not velocity; grounded future-pixel prediction grounds velocity (0.48)
   but leaves the latent **off-manifold** (`lam_inv=0` → predicted slots drift, rollout rel-MSE
   0.37→3.76). Artifacts: `results/plots/dz_phi_scatter.png` (‖Δz‖∝φ corr 0.94), `bounce_rollout*.png`.
5. **Per-slot VICReg + the vanishing-gradient collapse:** "emb_std 0.74" was masking it — within-slot
   std 0.002, between-slot 0.74 (VICReg fooled by fixed slot offsets). Per-slot variance *can't*
   escape collapse (∂var/∂z≈0 at the constant fixed point). The binder produced near-input-constant
   slots (attention input-invariant). → LESSON: variance reg prevents collapse, can't reverse it.
- **Phase-A verdict: encoder-side velocity recovered, predictor static-swamped** (the dynamic entity
  is a tiny fraction of a holistic latent). This is the entity-centric thesis's motivating problem.

## IV. Phase B — entity dynamics with the conditional-slot scaffold (THESIS RESULT; `PHASE_B_REPORT.md`)
1. **Conditional seeding (B1) + corrector SMEARING:** seeding dynamic slots from true positions broke
   the *total* collapse but the slot-attention corrector reads *global* features → every slot decodes
   ball+paddle ~0.95 (no one-slot-per-object). → the seed pins the query, the corrector smears the output.
2. **Receptive-field precheck — the real root cause:** conv3 RF = **36px** ≈ the 37px median inter-entity
   spacing → cells blend ball+paddle. conv1 RF = **8px** ≪ 37 → separable. (resolution ≠ receptive field.)
3. **Position-indexed conv1 read → BINDING SOLVED** (`entity_jepa_phaseB1_posbind.pt`,`_motion.pt`):
   each slot bilinear-samples conv1 (local) ‖ conv3 (content) at its seeded position. On *random* data
   (paddle-tracks-ball confound controlled, corr 0.999→0.154): off-diagonal **0.86→0.12**. First clean
   one-slot-per-object. → LESSON: judge specialization on decorrelated data.
4. **Bounce dynamics WORK** (`results/plots/bounce_phaseB.png`, `bounce_phaseB_multi.png`): crutch-honest
   rollout (seed 2 frames, NO future frames — predictor propagates velocity from slot state). Across
   **80 bounce windows**, beats constant-velocity on **7/8** (type,axis) geometries by **2.7–12×**.
   x-drift NOT systematic (|x|3.45 < |y|5.09) → the tracking-0 x-wander was one-off, not a reflection-law
   failure; the smear-creep confound RULED OUT (no systematic x corruption). **THESIS CLAIM ESTABLISHED:
   given binding, the relational predictor learns bounce *interactions*, not linear motion.**
5. **Compounding** (`results/plots/bounce_phaseB_chain.png`): win HOLDS through 2 bounces (pred/cv 0.69@1,
   0.52@2), erodes by 3 (n=10, thin). Limiter = straight-segment *drift* (velocity precision), not
   bounce-handling.

## V. Velocity-precision investigation (long sub-thread; all loss/parameterization levers FAILED)
Localized the limiter precisely with cheap reads:
- **oracle-v disambiguator** (`--oracle-v`): free 5.43 / teacher-forced 1.42 / oracle 0.15. Decomposition:
  CONTENT residual 3.48 (free−tf) + MECHANISM residual 0.60 (tf−oracle).
- **predicted-slot consistency** (`--pred-consistency`): predicted slots stay ON-manifold (rel-MSE 0.009)
  but velocity-readability COLLAPSES 0.98→0.53 → velocity is a *difference* of nearly-equal slots;
  differentiation amplifies the tiny error. → residual reformulation, not consistency loss.
- **Levers, each gated and each FAILED/orthogonal:**
  - **motion-content read** (`entity_jepa_phaseB1_motion.pt` is this, kept as base): orthogonal to the
    drift (helped *encoder* velocity, oracle 0.82→0.15; cleaned diagonal 0.36→0.17) — but free drift
    *worse* (4.90→5.43). → the drift is *predicted*-slot velocity, which a binder read can't touch.
  - **second-order integration** (`entity_jepa_phaseB1_so.pt`): FAILED, regressed every gate (readability
    0.53→0.02, free 5.43→36). Cause = the **acceleration target is zero-swamped** (87.5% of transitions
    have ~0 acceleration) → temporal laziness one derivative up; open-loop integration drifts at inference.
  - **direct-velocity head G0** (`entity_jepa_phaseB1_g0.pt`): FAILED the teacher-forced precondition
    (1.42→3.58); readability 0.53→0.28. Only the 2D projection of the 32-dim increment was constrained,
    and std inflated 0.07→0.17. → target-density rule (precheck) retroactively kills it.
  - **whitened-increment matching** (`entity_jepa_phaseB1_incr.pt`, killed at the pivot ~step1900):
    audit-justified (SCALE ratio 0.93 not inflated; COVERAGE — fresh readout 0.75 < ceiling 0.98).
    Scale-safe (std stayed 0.10). Result not gated — superseded by the strategy pivot.
- **drift audit** (`--audit`): the failure is COVERAGE not scale; readability decays gradually within the
  training horizon; the increment is supervised only for position, never velocity (the untouched variable).

## VI. STRATEGY PIVOT — validate CONTROL, not velocity precision
Reframe: velocity precision was measured against *baselines* (oracle), not the *task*. The model already
learned the hard thing (bounce interactions). Constant-velocity solves straight motion for free. The real
question: **is the model good enough to control the game?** Control-first ladder replaces velocity chasing:
G1a action→paddle · G1b catch-vs-miss · G1c tolerance · G2 reward/event heads · G3 planning vs cv-planner.

- **G1a action→paddle causal check** (`G1a_ACTION_PADDLE_REPORT.md`, `results/plots/g1a_action_paddle.png`,
  `results/g1a_output.txt`): **3072 held-fixed-state counterfactuals** (confound broken — same window,
  vary only the action, so a pass can't be ball-reading). DIRECTION 100/100/99.8%; DISCRIMINABILITY
  100% RIGHT>LEFT, separation min 3.8/median 6.9px (never overlaps, center AND near-wall); CURVATURE
  uniform (slope 0.31, no mean-regression). **VERDICT: PASS — action channel works AND magnitude is
  ACCURATE.** A first pass reported "29% attenuation" but that was a **yardstick error**: I compared vs
  a held-for-3-ticks ideal (12px), but the model is fed the interval-start action and the data's
  *realized* move per that action is only −3.3/+3.4px (the other 2 ticks vary) — the model MATCHES the
  data conditional. A free no-model data check settled it; a stride-1 retrain was launched and then
  found UNNECESSARY (killed). → LESSON: measure the model against the DATA conditional, not an idealized
  baseline (same wrong-baseline discipline as paddle-tracks-ball). → control foundation de-risked; G1b next.

## VII. Control validation (G1a/G1b) — necessity, not just prediction accuracy
- **G1a action→paddle (PASS):** 3072 held-fixed-state counterfactuals; direction 100%, discriminability
  100%, magnitude accurate vs the DATA conditional. The "29% attenuation" was a wrong-baseline phantom
  (compared vs a held-3-ticks ideal that never happens) — the same discipline applied to myself. A free
  data check settled it; a stride-1 retrain was launched then found unnecessary. (`G1a_ACTION_PADDLE_REPORT.md`)
- **G1b keep-alive MPC (model competent, task reaction-solvable):** first full-model MPC FAILED (overshoot
  from the G1a soft-paddle stride conditional) → fixed by using the model for ball-CROSSING prediction +
  realized paddle kinematics → model matches the tracker ceiling (0 misses). BUT gate-3 (beat CV) N.A.:
  CV never misses. Paddle-speed sweep (12/8/4 px): fast & mid CV-solvable, slow breaks the task (tracker
  collapses). **The discriminating band is EMPTY — keep-alive is a reaction task at every speed**, because
  CV re-bases and corrects after bounces whenever the paddle can reach. → necessity must come from AIMING,
  not keep-alive. Visuals: `results/g1b_keepalive.gif`, `results/g1b_prediction.gif` (model's predicted
  ball path + crossing overlay). (`G1b_KEEPALIVE_REPORT.md`)

## VIII. G2 — the scaffolded model is BLIND to non-seeded entities (measured)
Event/reward head on the frozen model. paddle_bounce predictable (best-F1 **0.67** — lives in the seeded
ball+paddle slots); brick_hit NOT (slots-only AP 0.16 / F1 0.24 = ball-region heuristic floor). B-light
(feed the observed grid): AP doubles 0.16→0.34 but F1 caps 0.38 — availability is real but a flat head
can't spatially bind ball-trajectory to grid occupancy. **The conditional scaffold seeds ball+paddle;
bricks are never tracked.** Rejected the geometric-aiming shortcut (would hide the hole behind an external
grid). (`G2_EVENTS_REPORT.md`, `jepa/g2_events.py`)

## IX. G2b — occupancy-dependent collision can't be a frozen-core residual (TWO findings, split)
First many-and-spatial entity class (~48 bricks), correctly a queried **field, not slots**. Target-density
precheck: supervise the DENSE next-occupancy (empty-frac 0.45) not the sparse change (0.06%, the
second-order trap). Built field + position-indexed local read (grid_sample 3×3) + dense occupancy head +
zero-init residual bounce correction on the FROZEN core.
- **Finding 1 (HEADLINE, architectural) — gate 4 FAIL, consistently backwards:** the brick-dependent bounce
  does NOT learn as an additive residual on the frozen core (present brick → ball descends *more*). The
  frozen predictor bakes in an occupancy-*averaged* bounce; a rare-event correction can't re-shape it.
  → **occupancy-dependent collision must be BUILT INTO the dynamics core (joint field-conditioned ball
  predictor), not added to it.** Generalizable result for learned unseeded entities.
- **Finding 2 (DEMOTED proxy) — gate 3:** one-step brick_hit caps F1 ~0.38. No-model diagnostic (true
  state→brick_hit): pos-only 0.27, +velocity 0.35, **stride-1 0.15 (finer is WORSE)**. Neither
  representation nor stride — it's a **discontinuous geometric collision event** (~3px flips clip/miss) a
  generic head can't learn even with perfect state. Stride hypothesis TESTED & REFUTED (opposite of the
  optical-flow resolution case). Gate 3 is a capped proxy → demote; the capability lives at the rollout
  level (gate 4). (`G2b_BRICK_FIELD_REPORT.md`, `jepa/g2b_brickfield.py`)
- **Methodological note (paper-worthy):** I initially merged these two failures under one "train
  end-to-end" banner; they have different causes and different fixes (joint training fixes gate 4 only,
  not the discontinuity-capped gate 3). Splitting them is what keeps the next run from misreading itself.

---

## Checkpoint map (jepa/*.pt)
| ckpt | what it is |
|---|---|
| `entity_jepa.pt`, `_combined.pt` | early flat/1-step JEPA (Phase 1/3) |
| `entity_jepa_recon.pt`, `_reconV2.pt`, `_pred.pt`, `_v3.pt`, `_v4.pt` | Phase-A decoder/recon/grounded-pred/lazy controls |
| `entity_jepa_phaseA.pt`, `_phaseA_v2.pt`, `_phaseA_v3.pt` | Phase-A flow-regularizer runs |
| `entity_jepa_phaseB1_posbind.pt` | binding SOLVED (position-indexed conv1, diagonal) |
| **`entity_jepa_phaseB1_motion.pt`** | **PROTECTED BASELINE** (motion-content; 0.53/5.43/beats-identity; G1a run on this) |
| `entity_jepa_phaseB1_so.pt` | second-order (failed control: open-loop drift) |
| `entity_jepa_phaseB1_g0.pt` | direct-velocity head (failed: TF regressed) |
| `entity_jepa_phaseB1_incr.pt` | increment-matching (killed at pivot) |

## Methodological lessons (the through-line, for the paper's discussion)
1. Binding ≠ position decodability — judge by masks, on decorrelated data.
2. Velocity is a temporal/predictive quantity — probe from slot dynamics, supervise as a dense target.
3. VICReg blocks spatial not temporal collapse; variance reg can't *escape* collapse (vanishing gradient).
4. `lam_inv=0` (pixel-only prediction) → off-manifold drift; need a stop-grad latent target.
5. Receptive field, not resolution, decides separability (conv RF < inter-entity spacing).
6. Cheap controlled prechecks before long runs (flow-vs-displacement, target-density, scale-vs-coverage,
   teacher-forced-must-not-regress) — each caught a wrong lever for free.
7. The N→N+1 ladder: laziness → static-swamping → smearing → RF-blending → predicted-slot velocity rot.
   Each negative result is a localization.
8. Measure against the TASK, not the oracle — let the task define the required precision (the pivot).
9. Score the model against the DATA's realized conditional, never an idealized baseline — the G1a "29%"
   phantom, the velocity-vs-oracle framing, and the paddle-tracks-ball confound are all the same error.
10. Necessity ≠ prediction accuracy — keep-alive is reaction-solvable, so a model that predicts bounces
    perfectly still isn't *required*; necessity needs a task reaction can't fake (aiming).
11. Verify, don't assume — two stride hypotheses, opposite outcomes (G1a stride artifact real; G2b stride
    refuted, finer is worse), same 30-second check. Make the cheap check mechanical.
12. Don't let one failure absorb another under a single banner — split findings by CAUSE, because they
    have different fixes (G2b gate 4 = joint training; gate 3 = intrinsic discontinuity, demote).
13. The entity thesis scales as a queried FIELD, not N slots, for many-and-spatial classes (bricks);
    but new-entity DYNAMICS can't be grafted onto a frozen seeded-entity core — they must be joint.

--- GEN1c (2026-06-13): rung 1 (unsupervised binding) DONE — deployed path pixels-only ---
14. A privileged seed is removable without retraining the core: swap bind_cond's true-(x,y) input for
    a pixels-only Transporter keypoint seed (identity self-discovered: launch + a LEFT/RIGHT probe-
    wiggle reveals the effector, motion picks the ball; calibration self-derived vs the motion blob).
    Specialization 1.00/1.00, rollout 9.0px (beats-CV 8/8), readout pseudo-label parity 0.998, closed
    loop ~12.5 b/1k-tk. Lessons: (a) a continuity motion-tracker drifts from a pre-launch bootstrap —
    snap to the blob nearest the keypoint each frame instead; (b) an audit classifier must match EVAL-
    harness names before INFER substrings ('control' ⊂ 'watch_control'); (c) "removed scaffolding" is
    proved by a mechanical audit (INFERENCE column clean) + the pixel-seed scorecard, not by assertion.
