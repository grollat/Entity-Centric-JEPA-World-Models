# Claude Code — GEN1 (redo): game-agnostic entity seed from CNN FEATURE PEAKS

## Why (and what went wrong before)
The first rung-1 detector (`ball=255`, `paddle=value-200`-in-bottom-region) was a smuggled Breakout
scaffold: it re-derived the true positions from hardcoded rendering constants, so the "transparent
swap" (corr 1.000) was vacuous and the result does NOT port. We need a **game-agnostic** seed —
locate entities from *learned features*, not pixel-value/region constants.

The idea (unsupervised keypoints, cf.\ Transporter / Kulkarni et al.\ 2019): a CNN feature map is
already a spatial response; a **spatial-softmax** over each channel gives an expected $(x,y)$; the
*entity* channels are the ones whose peaks track real objects (and move). This reuses the existing
frozen encoder. **DISCIPLINE: this is perception/seed only. Do NOT build a from-scratch
object-discovery training system. The cheap Stage-1 test below decides FREE-vs-IMPORT.**

## STAGE 1 — the cheap diagnostic: do the EXISTING features already localize? (gate everything on this)
On the FROZEN encoder (`jepa/entity_jepa_phaseB1_motion.pt`), **no training**, on RANDOM-policy data:
- Get the conv feature maps (`CNNEncoder.forward_maps`) per frame.
- For each channel $c$: **spatial-softmax** the $H{\times}W$ activation into a probability map, take the
  expected $(x,y)$ (sub-pixel). No thresholds, no value constants, no region masks.
- Score every channel's expected location against the TRUE ball and TRUE paddle position
  (ground truth, **eval-only**): per-channel correlation + median px error, across the dataset.
- Report the best ball-localizing channel and best paddle-localizing channel (corr, px err), and how
  many channels localize each entity.

**Decision (pre-committed):**
- Some channel localizes the ball AND some channel localizes the paddle at low error (target: corr
  $> 0.9$, median err $\lesssim$ a few px) $\Rightarrow$ a **free game-agnostic seed exists** $\rightarrow$ Stage 2.
- No channel cleanly localizes either entity $\Rightarrow$ **STOP. Do NOT build a keypoint encoder
  from scratch.** The JEPA features aren't keypoint-structured; flag to **IMPORT** a keypoint method
  (Transporter) and report. (Cap perception effort — the contribution is the dynamics recipe.)

## STAGE 2 — entity selection + the static case (only if Stage 1 passes)
- **Motion-selection (game-agnostic identity of *which* channels are entities):** which channels'
  expected-location MOVES across frames (corr of its displacement with frame-to-frame change)? Dynamic
  entities = moving keypoints. Confirms the ball; the paddle when it moves.
- **Static entity (the at-rest paddle — the known hard case):** does a channel's keypoint *persist*
  on the still paddle without motion? If only motion finds it, the game-agnostic fallback is
  **persistence/object-permanence** (track the last location), NOT an appearance value. Report which.
- No appearance constants anywhere.

## STAGE 3 — use the keypoint seed, re-run rung-1 gates HONESTLY (only if Stage 2 yields a usable seed)
Replace the appearance-hack seed feeding `bind_cond` with the feature-keypoint seed:
- **Gate 1 specialization diagonal** on RANDOM data vs the seeded baseline. NOTE: the keypoint seed is
  NOT a near-perfect copy of the true position, so this is now a **real** test (unlike the vacuous
  corr 1.000). Report the diagonal under the keypoint seed.
- **Gate 3 downstream** bounce rollout, keypoint-seed vs true-seed, both vs the true trajectory.
- **Identity** by temporal continuity (already game-agnostic; keep it).

## STAGE 4 — noisy-seed robustness (the deferred branch, now made live)
Report the keypoint seed's actual median px error, then quantify how downstream degrades vs seed
precision: inject 1–5px jitter into the seed and measure the specialization / rollout-error curve.
This is the **seed-precision $\rightarrow$ downstream budget** the binder needs — the number that
actually predicts cross-game behavior (where the detector will be noisier than Breakout's).

## Do NOT
- NO hardcoded pixel values, brightness thresholds, or screen-region priors — that IS the scaffold
  being removed.
- Do NOT build a from-scratch keypoint/object-discovery TRAINING system; Stage 1 decides free-vs-import.
- Score on RANDOM-policy data only (the paddle-tracks-ball decorrelation discipline).
- Perception/seed only — do NOT modify or re-claim the dynamics recipe; keep the effort capped here.

## Persist
`results/gen1b_keypoints.npz`: per-channel localization (corr, px err) for ball and paddle,
motion-selection scores, the static-paddle result, the keypoint-seed median px error, the rung-1 gate
numbers under the keypoint seed, and the noisy-seed $\rightarrow$ downstream curve.

## Reading
- Stage 1 free-localize $\Rightarrow$ entity seeds can come from LEARNED feature peaks (game-agnostic),
  no appearance constants — a real step toward cross-game.
- Stage 1 fail $\Rightarrow$ a clean, honest decision to IMPORT perception, not reinvent it.
- Stages 3–4 $\Rightarrow$ the real question the vacuous corr-1.000 dodged: does the dynamics survive a
  *realistically imperfect* seed?

## Transferable result this run banks
Either a game-agnostic, training-free entity seed from the encoder's own feature peaks (the honest
version of rung 1), or a clean fail that says "import a keypoint front-end" — with the perception
effort capped and the dynamics-recipe contribution untouched.
