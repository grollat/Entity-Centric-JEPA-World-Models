# Phase 0 — Learned self-supervised structured-slot front-end (pixels → dynamic slots)

**Goal:** ONE learned front-end mapping a pixel clip → a variable-count set of **structured slots**
`(position[sub-pixel], orientation, presence, appearance/identity)` with temporally stable identities, trained
**self-supervised**, **collapse-safe**, feeding the EXISTING position-indexed read unchanged. Replaces the per-game
seed (Transporter / blob-MOT). Design ref: `phase2/prompts/design_learned_structured_slot_frontend.md`.

**Why Phase 0:** the perception front-end is foundational and should precede the world-model work; the hand-built
unification (phase2) proved the wall is **learned data association**, not centroid precision (oracle-ID → +1.00).

## Non-negotiables (carry through every stage)
- R1 keep the local bilinear read (NO iterative slot-attention competition — collapse/smearing). Conv backbone (bounded RF).
- R2 sub-pixel positions: dense heatmap + local spatial-softmax (not mask centroids).
- R3 **association is the core learned problem** (motion-primary, appearance secondary; learned re-id + motion prior).
- R4 pose read on a foveated high-res crop.
- R5 motion-saliency coverage so downstream-cheap movers (shells) aren't dropped.
- R6 structured named slots `(p,o,π,e)` + anti-collapse (variance/cov/decorrelation/presence/e_∅).
- Backbone: ONE shared self-supervised conv (drop DQN-pretrain). Backward-compatible: axis-aligned games carry `o=∅`.

## Staged gates (pre-committed; stop/branch at each)
- **Stage 0 — soft-colour test bed + M1 opponency.** Add controlled soft-colour render to `phase2/sim` (per-entity
  hue/sat/lum, intervenable). M1: RGB→{L, R−G, B−Y}; magno/motion=luminance, parvo/appearance+e=chroma.
  - **Gate 0:** (a) ISOLUMINANT dissociation — an entity differing from the field only in hue at measured equal
    luminance is INVISIBLE to the magno/luminance motion channel yet DETECTED by parvo/chroma. (b) magno
    colour-blindness — equal-luminance different-hue → no spurious motion. (c) colour ablation ON vs OFF.
- **Stage 1 — Stage-A proposer** (dense sub-pixel structured detections + M2 foveal pose). Gate 1: coverage ≥
  per-game seeds; **oracle-identity binding R²=+1.00** (isolates precision from association).
- **Stage 2 — Stage-B learned association / re-id (THE CORE).** Gate 2: Breakout ball binding WITHOUT oracle id
  → R²→+1.00 (closes the +0.49 gap the persistence-pin failed); Pong sep ≥+0.30; Combat shells R²≈+0.89.
- **Stage 3 — cross-game generality + M3 feedback.** Gate 3: ONE arch, identical code/hparams, passes binding +
  dynamics + separation + the V1–V5 disentanglement battery on all 3 games, held-out game for tuned knobs.

## Validation harness (the headline deliverable; on the existing training sets)
- V1 per-(entity,attribute) encoding from the bound slot `z` (BFO decode ≫ base): pos, orientation, presence, id, velocity.
- V2 disentanglement by single-factor INTERVENTION (translate-only / rotate-only / spawn-despawn / recolour) →
  factor×attribute sensitivity matrix S; disentanglement = diagonal dominance.
- V3 DCI triple. V4 continuity gates (binding/sep/dynamics/variable-count). V5 identity-through-crossing (Combat).

## Self-supervised objective stack (no labels)
transport recon · motion-saliency coverage · JEPA multi-step prediction · fwd-bwd cycle-consistency ·
contrastive re-id on `e` (self-labelled from cycle-consistent tracks) · decorrelation/var/cov/presence ·
colour decorrelation (M1) · predictive-feedback consistency (M3, hard hallucination gate). Stage-2 fallback:
distill sim oracle tracks as TEACHER ONLY (never at inference).

## Updated spec (2026-06-23): + predictive-coding loop + active playground
- **Stage P0** (run FIRST, cheapest): PC precheck — residual ε=Φ−g(ẑ) sparser+mover-concentrated than Φ? gates the predictive direction.
- **Stage 3** reframed: proposer+binder read the RESIDUAL ε (surprise), not raw Φ (the deep M3 loop). Collapse guard: sg(Φ) target + variance floor + binding anchor; single-pass.
- **Stage 4** NEW: active playground (move & ROTATE shapes; efference-copy learns self-caused pose in isolation), developmental curriculum, intrinsic reward = learning progress dε/dt. **Gate 4 = does the WHOLE arch improve through play?** active>passive, monotone curves, agent-driven disentanglement, playground→games transfer. + V6.
- Build feedforward FIRST; do NOT build learned tracker (S2) + predictive loop (S3) concurrently; do NOT turn on active loop (S4) before feedforward works.

## Status
- [x] **Stage P0 — PC precheck   PASS** (conv1: ε mover-conc 10.3× vs Φ 3.1×, Gini 0.79 vs 0.62; conv2 weak → conv1 is the target)
- [x] Stage 0 — soft-colour + M1 + Gate 0   **PASS** (isoluminant: magno 0.11 vs luminant 44; parvo 59.2; lum std 0.02)
- [~] Stage 1 — proposer + oracle-ID binding   **near-pass** (local-softmax + coverage-loss → combat cov 100%, pong 73%, breakout 62%; ball binding **+0.97** ⇒ precision confirmed; remaining: pong/breakout coverage <seeds. paddle R² artifact = fixed-x low variance)
- [~] Stage 2 — learned association  **BUILT+TRAINED** (associator: cycle 0.006, w_p 3.46≫w_e 0.42 motion-primary; cycle-consistency+re-id+min_move gate). Gate-2 run blocked by venv TCC lock (clears on restart).  **two corrections in the spec:**
      (1) STATIC-STRUCTURE REJECTION IS CUMULATIVE-MOTION-GATED, NOT consistency-gated — a brick is MAXIMALLY
          cycle-consistent (never moves → perfect fwd-bwd id agreement → passes), so cycle-consistency KEEPS
          every brick. Carry the phase-2 blob-MOT `min_move` report gate (emit a track only once it has
          TRANSLATED over a window) or the 44%/61% field-spurious survives the tracker intact.
      (2) spurious-on-static-structure = the MISSING ENTITY-vs-FIELD distinction (bricks/walls are FIELD, phase-2
          occupancy/coupling path, not slots). The motion gate drops bricks that never translate but CANNOT
          resolve the still-entity-vs-static-field ambiguity (a Pong opponent still all clip ≡ a brick in that
          clip). The principled fix is the FIELD PATH returning at STAGE 3 (predictive residual ε is a field
          detector: a static brick is perfectly predicted → ε≈0). So Stage 2's motion gate cleans the EASY
          static spurious; Stage 3 is where static structure properly leaves the entity path — do not over-promise
          a tracker-only clean-up.
- [ ] Stage 3 — predictive residual loop (proposer+binder read ε=Φ−g(ẑ))  **FOUR front-loaded cautions (grollat 2026-06-23):**
      (#1 BIGGEST — false-regression-as-collapse) the proposer's ROLE CHANGES in the loop: it reads ε, and a
        well-predicted CV ball has ε≈0 → measured the Stage-1 way (detect every entity fresh each frame) it looks
        LOST and Stage 3 appears to regress. It hasn't — persistence comes from ẑ (slot carried forward), ε only
        CORRECTS (big at bounce, ~0 smooth); proposer-on-ε is a BIRTH/SURPRISE detector, not a re-detector. WIRE
        persistence-via-ẑ explicitly + measure coverage as "CARRIED-OR-DETECTED". (This is also why the loop
        RELIEVES coverage — but only if the persistence path exists.)
      (#2) TEST BRICK-CANCELLATION DIRECTLY, don't assume from P0: P0's mover-concentration is a RATIO (high from
        mover-amplify OR static-suppress OR both). Field-resolution needs specifically ε→~0 ON BRICKS/WALLS.
        Measure ε_static/Φ_static directly — requires g to actually predict the field, not guaranteed.
      (#3) INSTRUMENT THE COLLAPSE DETECTOR FROM STEP 1: monitor ε-energy, slot decodability, Φ-variance jointly
        every N steps; alarm/STOP if ε→0 while slots stop decoding (the trivial fixed point). Catch it at step 50.
      (#4) 3a BEFORE 3b; NO-REGRESSION GATE = THE FULL STAGE-2 BATTERY: residual front-end with predictor FROZEN
        (3a) first, only then joint (3b). Gate on preserving EVERYTHING earned — +0.99 binding, DECORRELATED
        separation, AND the 19% crossing — not just binding (the loop's failure mode is silently degrading the
        now-clean association). Collapse guard: sg(Φ) target + variance/info floor on Φ + binding as slot anchor;
        single-pass (predict t−1, subtract t), no iterative settling.
      (3a ORDER — PRESERVE BEFORE IMPROVE, grollat): the FIRST 3a milestone is NOT the static-relief gain — it is
        "the loop didn't break what worked". With g live + persistence-via-ẑ wired: does carried-or-detected
        coverage hold, does the full Stage-2 battery (+0.99 binding, decorrelated separation, 19% crossing) SURVIVE,
        is the collapse detector quiet? Green that FIRST, THEN chase dynamic-to-static energy. Rationale: optimize-
        first + a regression ⇒ you can't tell collapse vs persistence-wiring-bug vs loss — and caution #1 says the
        likely culprit is the WIRING, not collapse. So: green the no-regression gate, then optimize.
- [ ] Stage 4 — active playground + "improve through play" (Gate 4 / V6)

Report: `LEARNED_FRONTEND_REPORT.md`. Reuses `phase1/jepa` (models/binder), `phase2/sim` + episode loaders.
