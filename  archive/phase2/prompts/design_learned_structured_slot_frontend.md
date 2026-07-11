# Design — A learned, self-supervised pixels→dynamic-slots front-end (build-deferred until Combat cleared)

## Goal
One general front-end that maps a short pixel clip to a **variable-count set of structured slots**
— each carrying `(position [sub-pixel], orientation, presence, appearance-embedding)` with **temporally
stable identities** — trained **without labels**, **collapse-safe**, and feeding the EXISTING
position-indexed read unchanged. It replaces the per-game seed selection (Transporter for fixed-count,
blob-MOT for variable-count); everything downstream (binder, relational predictor, pose channel, efference
head, coupling) is untouched.

**Status: DESIGN ONLY.** Do not build until Combat is cleared (standing directive). This is the spec.

## The spec the hand-built arc produced (hard requirements, each tied to a banked result)
- **R1 — learn the *where*, keep the local *read*.** Iterative slot-attention competition smears neighbours
  and has a constant-attention collapse fixed point (§2.3). So the learned part emits *positions*; binding
  stays the local bilinear read. Never feed a competed slot distribution into iterative attention.
- **R2 — sub-pixel localization, not mask centroids.** Precision is detector-limited and the slot carries
  1.8px; the unification's +0.49 was NOT centroid precision (oracle-identity probe → +1.00). Use a dense
  heatmap + local spatial-softmax (Transporter-grade), not a reconstruction mask centroid.
- **R3 — DATA ASSOCIATION is the central learned problem.** The unification wall: CV overshoots bounces
  ~2×speed and wider gates mis-associate ball↔paddle; a persistence switch made it *worse* (locks in wrong
  matches). So association must be **learned** (appearance re-id + a learned motion prior), first-class — not
  a heuristic tracker bolted on.
- **R4 — pose read at high resolution, foveated.** Conv downsampling destroys small-sprite anisotropy
  (Appendix B); read orientation on a foveated crop per slot.
- **R5 — the self-supervised objective must not sacrifice downstream-cheap entities.** A recon/prediction
  loss under-weights tiny/rare movers (shells dropped to 69% under ES). Add an explicit motion-saliency
  coverage pressure so every mover gets a slot regardless of downstream value.
- **R6 — structured slots + anti-collapse.** Keep explicit named fields (position/orientation/presence) so
  BFO/separation probes still apply; carry the decorrelation recipe + variance/covariance + presence/`e_∅`.

## On the backbone (do we still need the CNN?) — yes, but its role changes
Keep **convolution**: its *bounded receptive field* is what makes the local read clean (a feature at `p`
summarizes only a neighborhood of `p`). A global-attention ViT would mix every entity's content at every
location — exactly the smearing R1 forbids. So conv stays, and the two-depth read (RF8/RF36) + adaptive depth
survive. What changes: (a) the **two** current conv stacks (frozen DQN encoder + separate Transporter conv)
**merge into ONE shared backbone** feeding both the proposer (Stage A) and the local content read — the
appearance embedding `e` and the binder's content read are the same local-read operation. (b) The
**DQN-pretrained-then-frozen recipe is itself a scaffold** (needs a per-game RL agent; unavailable for real
video) — replace it with a **self-supervised-pretrained** backbone (transport recon + prediction +
cycle-consistency), optionally frozen afterward to keep binding stability. The CNN survives; the DQN
dependency does not. For real video: a deeper conv backbone or a conv-stem with *local windowed* attention —
never global attention at the feature-read stage.

## Architecture (detect → learned-associate → structured emit)

### Stage A — per-frame structured proposer (learned, sub-pixel, variable-count)
Encoder features → a **dense objectness heatmap** (CenterNet/Transporter style). Extract a *variable* number
of detections at peaks above an adaptive objectness threshold (or top-k with a learned stop). Per detection:
- **position** `p` — local **spatial-softmax** in a window around the peak → sub-pixel (R2, the +1.00 path).
- **appearance embedding** `e` — a learned descriptor read from features at `p` (the re-id signal for R3).
- **orientation** `o` — a small head on a **foveated** high-res crop at `p`; initialise from the shape-moment
  tensor (existing), learn a residual (R4).
- **objectness/presence** `π` — the birth/exists logit.

No slot-attention competition here — a dense field + local peak extraction is the collapse-free route to a
variable count of precise positions (R1).

### Stage B — learned temporal association / re-id (the core; R3)
A recurrent slot state (SAVi-shaped) where each live slot is matched to Stage-A detections by a **learned
affinity** over *both* a predicted position *and* the appearance embedding `e`:
- **Learned motion prior** (fixes the bounce failure): each slot predicts its next position from recent slot
  history via a small **association-local** learned dynamics head, so the prior *anticipates* reversals rather
  than sailing through them. **DO NOT use the world-model `ẑ_{t+1}` as the association prior** (REFUTED
  2026-06-23): closing the loop into identity inherits the binder's swap and *entrenches* it — empirically
  the loop amplified crossing ID-switch 11→17%, and a confidence-gate cannot rescue it because an identical-
  object swap is a *confident* error (the swapped predictions decode apart cleanly; nothing looks uncertain).
  Association stays feedforward; the loop touches the read, not identity (see "loop scope" below).
- **Affinity** `a_ij = w_p·sim(p̂_i, p_j) + w_e·sim(e_i, e_j)`. **Spatiotemporal continuity is primary,
  appearance secondary** — the human-MOT lesson: people track *identical* objects (ball↔paddle, identical
  tanks) by smooth-motion prediction, not appearance, because appearance can't disambiguate identical
  objects (exactly the Combat crossing wall). So weight the motion prior heavily and use `e` only to break
  ties when shapes/colours actually differ (player vs enemy tank). Train with a **differentiable soft
  assignment** (Sinkhorn/OT); infer with hard Hungarian.
- **Births/deaths** via `π`: an unmatched high-objectness detection spawns a slot; a slot unmatched for `k`
  steps releases it (→ `e_∅`, masked). This is the variable-count mechanism, now learned.

### Stage C — structured emission → the existing binder
Emit per slot `(p, o, π, e)` with **named fields**. `p` feeds the unchanged position-indexed read; `o` the
additive pose channel; `π` the variable-count masking + `e_∅`. Downstream is byte-identical to today — Stage
A+B are a drop-in for the seed.

## Biological completion modules — color + the missing stages (future-proofing)
The mapping to the human visual front-end (retina→magno/parvo→V1→dorsal/ventral→object-files/visual-indexes→
corollary-discharge) was tight but had gaps. These modules close them. Each is tagged **[core]** (earns its
place on games now, build + validate immediately) or **[real-video]** (present but *degenerate/dormant* for
games — the `ori=∅` discipline — wired in so the architecture is future-proof, activated at the real-video
rung). All preserve R1–R6 (local read, structured slots, anti-collapse).

### M1 — Color opponency **[core]** (the missing parvo half)
Atari frames are RGB and entities are *colour-coded* (green player, blue enemy, yellow shell), so colour is a
strong, currently-unused entity cue. At the input, transform RGB → **opponent channels**
`{luminance L+M, red-green L−M, blue-yellow S−(L+M)}` (a fixed efficient-coding transform — opponent axes are
the decorrelating basis of natural colour, Buchsbaum-Gottschalk; optionally learn a residual). Route them
biologically: the **magno/motion channel uses LUMINANCE only** (magno is colour-blind — also avoids chromatic
motion noise); the **parvo/appearance channel + the `e` embedding use the chromatic channels** (colour now
disambiguates player↔enemy, helping Stage-B tie-breaks). This also feeds the project's decorrelation theme —
the opponent transform *is* a colour-decorrelation. Cost: tiny. Likely improves detection + re-id on every
colour game.

### M2 — Foveal / log-polar detail sampler **[core]** (cortical magnification)
Keep the **uniform Cartesian conv map** for detection + binding (translation equivariance is load-bearing for
the local read — do NOT log-polar the main map). Add a **fixation-centred high-res sampler** that, at each
slot position, samples a foveated patch (dense centre, falling-off surround) for the **pose/fine-appearance
read** — the proper version of today's uniform crop. Periphery (coarse uniform map) = *where*; fovea (high-res
at the attended object) = *what/pose*. Wins: cleaner pose substrate (R4) and, for real video, large compute
savings (don't process full-res everywhere).

### M3 — Top-down predictive feedback **[core, gated]** → the predictive-coding residual loop
The deep realization (see the dedicated section **"Predictive-coding residual loop"** below): the world model
*renders* a predicted feature map `g(ẑ)` and the front-end carries only the **residual `ε = Φ − g(ẑ)`**;
the **binder AND the proposer read `ε`** (surprise), not raw `Φ`. The shallow version (objectness-prior
threshold-lowering near `ẑ`, association prior, gaze prior) is the t=0 / pre-loop fallback. Hallucination
guard stays mandatory: feedback lowers a threshold, never creates a detection without feedforward evidence.

### M4 — Active gaze / saccade policy **[real-video]** (superior colliculus — "where to look next")
A learned controller selecting the next fixation to **maximise information gain** — fixate where identity/
position is most uncertain (active inference), biased by the value-model/planner (task-relevant looking). It
is the *voluntary saccade* to C2's *involuntary microsaccade*, and the perceptual twin of the action policy
(gaze IS an action → the **efference-copy head already handles its visual consequence**, closing the
active-vision loop). **Games:** mostly dormant (full frame visible) — but engages when foveal budget < object
count, deciding which objects get the high-res read. **Real video / embodiment:** essential.

### M5 — Color constancy + explicit oriented substrate **[real-video, optional]**
(a) **Colour constancy / adaptation** (von Kries illumination normalisation, per-frame white-balance + local
contrast normalisation) — dormant for games (constant illumination), needed when lighting varies. (b) An
**explicit oriented-filter substrate** (Gabor/learned-oriented conv) bridging the V1-edge-orientation vs
object-pose level mismatch — the conv already learns oriented filters *implicitly*, so this is fidelity, not
capability; add only if articulated/part-level orientation (real video) needs a cleaner local-orientation
input. Both off for games.

### Full flow with all modules
```
RGB → [M1 opponent transform] → {luminance, R-G, B-Y}
   ├─ luminance·temporal ─────────────→ magno / motion channel
   └─ chromatic·spatial ──────────────→ parvo / appearance channel
→ [shared conv backbone, bounded RF] → uniform Cartesian Φ (peripheral 'where' map)
        ↑ [M3 top-down objectness prior from ẑ_{t+1}, threshold-lowering only]
→ Stage A proposer  → variable-count detections (sub-pixel p, appearance e, presence π)
→ [M2 foveal sampler @ each p] → pose head o   (+ M5 oriented substrate, real-video)
→ Stage B learned association/re-id (motion-primary, FEEDFORWARD; e secondary; NO ẑ feedback into identity)
        ↑ [M4 gaze policy: next fixation by info-gain/value — real-video; efference-copy closes the loop]
→ Stage C structured (p,o,π,e) → existing local position-indexed read → binder → predictor
   [M5 colour-constancy normalisation sits at the very front, dormant for games]
```

## Predictive-coding residual loop (the deep M3) + active inference
Turn the feedforward front-end into a **predictive** one: the world model predicts DOWN into an early feature
map, and the front-end carries only the **residual / surprise**. (Full coarse design:
`design_predictive_coding_residual.md` if split out; summarised here as it's now part of the front-end.)

**LOOP SCOPE (the central architectural result, 2026-06-23 — paper-worthy):** the predictive loop refines
the **read** (binding / where / surprise / field-resolution) but must **NOT close into identity**
(association). Perception-of-properties is loop-corrigible; identity-assignment among identical entities is
not — a swap is a flat direction of the objective the loop can only entrench (empirically 11→17% crossing
ID-switch when `ẑ` fed association). So: `ε → binder` ✓; `ẑ → association` ✗. Association stays feedforward.
(Provable via Fisher-information / symmetry — proved in `phase2/theory/loop_corrigibility.{md,tex}`, T1–T5:
corrigible ⟺ identifiable ⟺ positive Fisher info; identity is the renderer's zero-Jacobian / label-switching
direction, so `ẑ→association` is a positive-feedback map on a flat direction. Energy-gap law
`ΔE = ⟨Δd,Δμ⟩/σ_p² + ⟨Δê,Δe⟩/σ_e²` quantifies the crossing; predicts a colour-vs-speed dissociation because
the loop closes through a grayscale renderer.)

**Mechanism (one level, single-pass).** `x = Φ¹` (conv1, high-res RF8); `z` = slot-state + predictor; a NEW
**top-down head `g`** renders `ĝ_t = g(ẑ_t)` (predicted from t−1 slots); the residual `ε_t = Φ_t − g(ẑ_t)`
is what the **binder** carries (and the proposer's *birth/surprise* detection — NOT identity). Static
(predicted) → `ε≈0`; movers/collisions (unpredicted) → large `ε`. Single top-down pass (predict-from-t−1,
subtract-at-t) — deliberately NOT iterative settling (avoids the slot-attention instability); iterative is a
late, generative-prior-stabilised option only.

**Why this is the keystone, not an add-on — five synergies:**
- **Subsumes motion-saliency (objective #2).** `ε` IS the principled saliency map; stop hand-weighting recon
  by optical flow — detect on surprise. "An entity is a locus of prediction error."
- **Your motion channel is this loop with a trivial `g`.** Frame-diff `Φ_t−Φ_{t−1}` = `ε` with
  `g=persistence`. Learned `g` generalises it: a constant-velocity ball is *predicted* and cancels, a
  **bounce lights up** → `ε` is a **surprise/event detector**, the structural bridge to the BFO
  occurrents gap (events are where prediction fails).
- **Drives births (R4).** An unpredicted (new) object = high `ε` = spawn — variable-count birth detection
  falls out of the residual.
- **May subsume the brick-field residual `ρ`.** `ρ` is spatial ("not an entity"); `ε` is temporal-predictive
  ("not predicted"). If `g` predicts the static field, `ε` already cancels it and the coupling becomes a read
  on a prediction-error field — `ε` likely **retires** the hand-built `ρ` module (descaffolding win; test it).
- **Closes the decode-vs-use gap (hypothesis).** `z` is *defined* as what generates `g(z)`, so a quantity
  can't be "present but unused" — to reduce `ε` it must be in the generative path. (Complements, doesn't
  replace, the occurrents-by-rollout rule.)

**Active inference — the link to "play like a baby."** Predictive coding + acting to minimise expected
surprise = active inference. `ε` is surprise; **`dε/dt` is learning progress = the curiosity reward** for
the gaze/action policy (M4) — seek states of high-but-falling `ε` (the Goldilocks zone). The **simple-shape
curriculum is required, not decorative:** complex scenes from frame one give `g` nothing to predict
(`ε=everything`, no signal); simple shapes let `g` learn to predict so `ε` becomes meaningful — the
curriculum bootstraps `g`, and `g`'s residual is what makes detection + curiosity work. A **developmental
playground** (controllable primitives; acuity/contrast/colour/count/motion/occlusion knobs, ramped on falling
prediction error) generalises the Stage-0 soft-colour test bed into the active self-generated-data loop.

**Staged retrofit (cheapest-first; layered on the feedforward build, not concurrent):**
- **PC-Stage 0 — precheck NOW (no loop training, decisive).** Existing trained predictor + a quickly-fit `g`,
  everything else frozen: render `ε`, measure whether its energy concentrates on movers/collisions and
  sparsifies vs raw `Φ`. Sweep conv1 vs conv2 (default conv1). GATE: `ε` demonstrably sparser + mover-
  concentrated than `Φ`, else conv1 is the wrong target — fix before any loop. *This is the single cheapest,
  most decisive experiment on the table; run it before the learned-front-end build.*
- **PC-Stage 1 — residual front-end, predictor frozen.** Proposer + binder read `ε`; train only `g` + the
  reads on `L_pred=‖ε‖² (sg target)` + binding. GATE: no-regression on Breakout/Pong binding; dynamic-to-
  static energy ratio improves vs feedforward.
- **PC-Stage 2 — close the loop (joint, careful).** Train encoder + `g` + predictor jointly. **Collapse guard
  (the central risk, `ε≡0` trivial solution):** `sg(Φ)` as `g`'s target (Φ can't be driven to 0), a
  variance/info floor on Φ, the binding objective as slot-side anchor. Stop if `ε→0` everywhere AND slots
  stop decoding.
- **PC-Stage 3 — iterative settling (optional, late, gated on stability).**

**Sequencing with the main build:** run PC-Stage 0 first (now). Build the feedforward learned front-end
(Stages 1–2 above) to working disentangled slots. THEN retrofit PC-Stages 1–3 — but design the proposer's
read interface so `ε` is a drop-in for `Φ`, so the retrofit is clean. Do NOT build the learned tracker and
the predictive loop concurrently (two collapse-prone learned components interacting).

## The self-supervised objective stack (no labels anywhere)
1. **Transport reconstruction** (Stage A) — reconstruct a later frame by transporting features at detections
   → pulls keypoints onto movable/reconstructable structure. [Transporter]
2. **Motion-saliency-weighted coverage** — upweight recon error at high-flow/high-frame-diff pixels so every
   mover is covered (R5, the shell law).
3. **JEPA multi-step prediction** in slot space — the existing world-model loss; good slots+association
   predict well.
4. **Forward-backward cycle-consistency** on tracks — track forward then backward, penalise identity
   disagreement: a label-free association signal (R3). [motion-grouping / cycle-tracking lineage]
5. **Contrastive re-id** on `e` — same-track-across-frames positive, different-track negative, **self-labeled
   from the cycle-consistent tracks**.
6. **Decorrelation recipe + variance/covariance + presence** regularisers — anti-collapse (R6, existing).
7. **Colour decorrelation** (M1) — the opponent transform is fixed/efficient-coding; if learned, a
   whitening objective on the colour statistics yields the opponent axes for free.
8. **Predictive-feedback consistency** (M3) — the routed `ẑ_{t+1}` prior is supervised by the same JEPA loss;
   the precision/hallucination gate is a hard constraint, not a loss term.
9. **Gaze info-gain** (M4, real-video) — fixate to minimise identity/position posterior uncertainty (active
   inference), biased by value; label-free (uncertainty + prediction error).

## Why it's collapse-safe and probeable (vs a naive SAVi)
The two collapse modes are (a) the heatmap collapsing to few blobs — guarded by the variance term + the
transport objective; (b) association swapping/merging identities — guarded by cycle-consistency + contrastive
re-id. We specifically AVOID the worst collapse (iterative slot-attention competition for binding) by keeping
the local read. Slots stay structured (named fields), so every BFO/separation/decode probe still applies.

## Staged build & validation (research plan, pre-committed gates)
- **Stage 0 — colour test bed + M1 validation (do early, decisive for the colour model).** Instrument the
  custom sims (`phase2/sim`) with **controlled SOFT colour** per entity (low/moderate saturation, realistic
  not cartoon-pure — soft colour forces the opponent channels to do real work and approximates real video,
  where a pure-RGB flag would make detection trivial). Feed RGB → M1. Validate the *full* colour model on
  games, not deferred:
  - **Ablation:** colour ON vs OFF → effect on detection coverage, Stage-B re-id tie-breaks (player↔enemy),
    binding/separation.
  - **Isoluminant stress test (the decisive one):** render an entity that differs from the field ONLY in
    hue, not luminance. It must be **invisible to the magno/luminance motion channel** yet **detected by the
    parvo/chromatic channel** — the biological signature (isoluminant motion breaks down, form survives). If
    M1's magno=luminance / parvo=chroma routing is correct, this passes; if motion "sees" the isoluminant
    object, the channels are leaking.
  - **Magno colour-blindness check:** two equal-luminance different-hue entities produce no spurious motion.
- **Stage 1 — proposer alone.** Train Stage A self-supervised on all games (now colour-fed). Gate: coverage ≥
  the per-game seeds; **oracle-identity binding +1.00** (precision was never the problem — confirm).
- **Stage 2 — learned association (the decisive one).** Add Stage B. Gate: Breakout ball binding **without**
  oracle identity approaches **+1.00** (learned re-id closes the +0.49 association gap); Pong separation gaps
  hold (≥+0.30); Combat shells stay bound (R²≈+0.89). This is the test the persistence-pin failed.
- **Stage 3 — cross-game generality (the unification gate).** ONE architecture, identical code/hparams,
  passes binding + dynamics + separation on Breakout, Pong, Combat, with a **held-out game** for anything
  tuned. Closes the descaffolding ladder if it passes.
- **Stage 4 — real-video stress (later).** Ego-motion via the efference/action global-flow cancellation;
  feature-target recon (DINOSAUR-style) for textured scenes. Out of scope until the games ladder.

## Risks (honest)
This is the deferred collapse-risk differentiable build. It is lower-risk than a naive learned slot model by
construction (dense detection + explicit learned association, not iterative competition; structured outputs;
the existing anti-collapse recipe). The genuine open risk is Stage 2: whether label-free cycle-consistency +
contrastive re-id supply *enough* association signal to beat the hand-built per-game seeds — if not, the
fallback is a small amount of self-generated association supervision (the deterministic sim affords
oracle tracks to distill from, used only as a teacher, never at inference).

## Module reuse map (most of this already exists)
| Need | Have today | New work |
|---|---|---|
| sub-pixel keypoints (Stage A `p`) | Transporter spatial-softmax | dense variable-count head + adaptive objectness |
| pose (`o`) | foveated shape-moment + learned residual | learn the residual head |
| variable-count binder (`π`, `e_∅`) | `models.py` variable_count | — |
| local read (R1) | position-indexed bilinear read | — |
| efference / ego-motion prior | action→Δ head | wire into the association motion prior |
| anti-collapse | decorrelation recipe, var/cov, presence | apply to the proposer + association |
| **learned association / re-id (R3)** | — (blob-MOT is hand CV) | **the core new build: affinity + Sinkhorn + cycle-consistency + contrastive re-id** |
| colour opponency (M1) | sims render colour; pipeline currently greyscale | opponent transform + magno=luminance/parvo=chroma routing |
| **colour test bed + validation** | custom sims (`phase2/sim`) | **soft-colour rendering option + isoluminant stress test** |
| foveal sampler (M2) | uniform crop today | fixation-centred high-res sampler |
| top-down feedback (M3) | `ẑ_{t+1}` exists | route to objectness prior + precision/hallucination gate |
| gaze policy (M4, real-video) | — | info-gain controller; efference-copy closes the loop |

## One line
Replace the per-game seed with a **learned structured-slot tracker**: a sub-pixel dense proposer + a
**learned data-association/re-id core** (the actual wall the diagnostic found) + cycle-consistency &
contrastive self-supervision, emitting structured `(p,o,π,e)` into the unchanged local read — collapse-safe
because binding stays a local read and slots stay structured, general because association is learned, not
per-game tuned.
