# Claude Code — BUILD: learned self-supervised structured-slot front-end (pixels → dynamic slots), all 3 games

Design reference: `phase2/prompts/design_learned_structured_slot_frontend.md` (read it first — this is its
executable build). Goal: replace the per-game seed (Transporter / blob-MOT) with ONE learned front-end that
maps a pixel clip → a **variable-count set of structured slots** `(position, orientation, presence,
appearance/identity)` with temporally stable identities, trained **self-supervised**, **collapse-safe**, and
feeding the EXISTING position-indexed read unchanged. Validate on the existing Breakout / Pong / Combat
training sets, and prove the slots **encode each entity's key attributes** and are **disentangled**.

This is **phase 0** (a new `phase0/` folder — perception is upstream of the model; it stays phase 0 until it
transfers to games). It reads the existing game infra (sims, episode generators, encoder, `models.py` binder,
`mot_to_slots`) from phase1/phase2 — it does NOT fork them. Two structural commitments beyond the feedforward
front-end: (i) the front-end becomes **predictive** — a top-down head renders a prediction and the front-end
carries only the residual/surprise (the deep M3, Stages P0+3); (ii) an **active playground** lets the
architecture *move and rotate shapes* and learn from self-generated experience, with the headline test that
the **whole architecture measurably improves through play** (Stage 4).

## Non-negotiables (carry through every stage)
- **Keep the local read (R1).** The learned part emits *positions*; binding stays the bilinear read at those
  positions. NO iterative slot-attention competition (collapse + smearing). Keep conv backbone (bounded RF).
- **Structured slots (R6).** Emit explicit named fields `(p, o, π, e)`; the slot stays BFO-probeable.
- **Sub-pixel positions (R2).** Dense heatmap + local spatial-softmax, not a mask centroid.
- **Association is the core (R3).** Motion-primary, appearance secondary (human-MOT: identical objects track
  by spatiotemporal continuity).
- **Backbone:** ONE shared self-supervised conv (drop the DQN-pretrain scaffold). Optionally freeze after a
  self-supervised pretext to preserve binding stability.
- **Backward-compatible:** axis-aligned games carry `o=∅`; real-video modules (M4, M5) are wired but dormant.
- **Predictive front-end is the destination:** the proposer + binder ultimately read the residual
  `ε = Φ − g(ẑ)` (surprise), not raw `Φ`. Build feedforward first, retrofit the loop (Stage 3) — do NOT
  build the learned tracker and the predictive loop concurrently (two collapse-prone learned components).
- **One change at a time; cheapest-check-first** (the PC precheck, Stage P0, runs before any loop training).

---

# STAGE P0 — Predictive-coding precheck (run FIRST; cheapest, decisive, no loop training)
Using the **existing trained predictor** + a quickly-fit top-down head `g` on **frozen everything else**:
render `ĝ_t = g(ẑ_t)` (predicted from t−1 slots), compute the residual `ε_t = Φ_t − g(ẑ_t)`, and MEASURE —
does `ε` energy concentrate on movers/collisions and vanish on the static scene? Is it sparser / higher-
contrast than raw `Φ`? Sweep the prediction target conv1 vs conv2 (default conv1: high-res, local, matches
the binder's read; deeper smears).
**Gate P0:** `ε` is demonstrably sparser + mover-concentrated than `Φ`. If not, conv1 is the wrong target —
fix BEFORE building the loop. This validates the whole predictive direction for the price of one fit.

---

# STAGE 0 — Soft-colour test bed + M1 opponency + isoluminant validation
**Build.** Add a controlled **soft-colour** render option to `phase2/sim` (Breakout, Pong, Combat): each
entity gets a low/moderate-saturation hue (realistic, not cartoon-pure). Expose per-entity (hue, saturation,
luminance) so colour can be intervened on (used again in the disentanglement battery). Add the **M1 opponent
transform** at the input: RGB → `{luminance L=0.2126R+0.7152G+0.0722B, red-green, blue-yellow}` (fixed
efficient-coding basis; optional learned residual). Route **magno/motion = luminance only**, **parvo/appearance
+ `e` = chromatic**.

**Gate 0 (decisive for the colour model):**
- **Isoluminant dissociation:** render an entity differing from the field ONLY in hue at *measured equal
  luminance*. It must be **invisible to the magno/luminance motion channel** yet **detected by the
  parvo/chromatic channel**. (If motion "sees" it, luminance is leaking — fix the transform.)
- **Magno colour-blindness:** two equal-luminance different-hue entities → no spurious motion.
- **Ablation:** colour ON vs OFF → detection coverage + (later) re-id tie-break improvement.

---

# STAGE 1 — Stage-A proposer: dense sub-pixel structured detections (+ M2 foveal pose)
**Build.** Shared conv backbone → **dense objectness heatmap**; extract a *variable* number of detections at
peaks above an adaptive objectness threshold (or top-k + learned stop). Per detection emit: **position `p`**
(local spatial-softmax → sub-pixel), **appearance/identity embedding `e`** (learned descriptor at `p`, from
the chromatic channel), **presence logit `π`**. Add the **M2 foveal sampler**: high-res patch at each `p` →
**orientation head `o`** (init from the shape-moment tensor, learn a residual; `o=∅` for axis-aligned games).
**Self-sup:** transport reconstruction + motion-saliency-weighted coverage (so tiny/rare movers — shells —
are not dropped) + variance/decorrelation anti-collapse.

**Gate 1:** coverage ≥ the per-game seeds on all 3 games; **oracle-identity binding R² = +1.00** (feed
oracle identities into `mot_to_slots`; this isolates the proposer's precision from association — must hit the
fixed-count reference, confirming precision was never the wall).

---

# STAGE 2 — Stage-B learned association / re-id (THE CORE)
**Build.** A recurrent slot state matched to Stage-1 detections by a **learned affinity**
`a_ij = w_p·sim(p̂_i,p_j) + w_e·sim(e_i,e_j)` with **`w_p ≫ w_e`** (motion-primary). `p̂` from an
**association-local** learned motion prior so it **anticipates bounce reversals** instead of CV-overshooting
them. **DO NOT use the world-model `ẑ_{t+1}` as the association prior (REFUTED 2026-06-23):** feeding the
predictive loop into identity entrenches swaps (crossing ID-switch 11→17%) — a confident-swap a precision
gate can't catch; association stays **feedforward**. Births/deaths via `π` → `e_∅` + variable-count mask.
Train assignment with **Sinkhorn/OT**
(differentiable); infer hard Hungarian. **Self-sup association signal:** forward-backward **cycle-consistency**
+ **contrastive re-id** on `e` self-labelled from cycle-consistent tracks + the downstream JEPA prediction loss.

**Gate 2 (the decisive build — the test the persistence-pin FAILED):** Breakout ball binding **without oracle
identity** → **R² approaches +1.00** (learned re-id closes the +0.49 association gap); Pong separation gaps
≥ +0.30 (decorrelated); Combat shells stay bound (R² ≈ +0.89) AND tanks survive crossings better than blob-MOT.

---

# STAGE 3 — Predictive-coding residual loop (the deep M3) + cross-game generality
**Build the loop (PC precheck P0 must have passed).** Add the top-down head `g`; the **proposer AND binder
read the residual `ε = Φ − g(ẑ)`** instead of raw `Φ` (detection becomes surprise-driven). Retrofit in
substages: **(3a)** residual front-end, predictor frozen, train only `g` + the reads on `L_pred=‖ε‖²` (with
`sg(Φ)` as `g`'s target) + binding — gate: no-regression on Breakout/Pong binding, dynamic-to-static energy
ratio improves. **(3b)** close the loop end-to-end (encoder+`g`+predictor joint). **Collapse guard (central
risk, `ε≡0`):** `sg(Φ)` target so Φ can't be driven to zero + a variance/info floor on Φ + the binding
objective as slot-side anchor; STOP if `ε→0` everywhere AND slots stop decoding. Keep it **single-pass**
(predict-from-t−1, subtract-at-t) — no iterative settling (slot-attention instability); iteration is a late,
gated option. Synergies to verify: `ε` subsumes the motion-saliency weighting; an unpredicted object = a
birth; `ε` lights up on collisions (an **event detector** — probe the occurrents gap); test whether `ε`
**retires the hand-built residual-field `ρ`** (the field read becomes a prediction-error read). Wire M4
(gaze) / M5 as dormant stubs.

**Gate 3 (the unification gate):** ONE architecture, identical code/hparams, passes binding + dynamics +
separation + the full attribute/disentanglement battery (below) on Breakout, Pong, AND Combat, with a
**held-out game** for anything tuned. Pass ⇒ per-game seed retired, descaffolding ladder CLOSED, paper §2.2
rewritten to the single learned front-end.

---

# STAGE 4 — Active playground + developmental loop (move & rotate shapes; "does the whole arch improve?")
**Build the playground** (`phase0/playground`, extends the Stage-0 test bed): simple shapes on a soft-colour
field — **disc** (no orientation), **bar / triangle / L** (clear orientation, so rotation is observable) —
with knobs for **acuity (low-pass blur), contrast, colour, count, motion, occlusion**. **The architecture can
ACT:** an action interface that **TRANSLATES and ROTATES** a selected shape (the effector the agent controls),
giving clean action→(Δposition, Δorientation) so the **efference-copy head learns self-caused pose change in
isolation** — the Combat capability, but controllable. **Curriculum:** start poor-acuity / few high-contrast /
slow; ramp acuity→colour→count→speed→occlusion, each level **gated on prediction error falling** (master a
level before adding complexity — also de-risks the Stage-3 collapse: simple stimuli bootstrap `g` and the
proposer stably, exactly why the developmental order matters).

**The active-inference loop.** front-end → slots → predictor → residual `ε` → **intrinsic reward = learning
progress `dε/dt`**: the gaze/action policy acts to seek high-but-falling surprise (the Goldilocks zone),
generating its own training data. Moving/rotating shapes is the infant-manipulation analogue — the
architecture learns from self-generated sensorimotor experience, not a fixed dataset.

**Gate 4 — does the WHOLE architecture improve through play? (the headline test you asked for)**
- **Active > passive (the value of agency):** the front-end+model trained by the curiosity-driven active loop
  beats one trained on a **matched-budget passive** stream (random/fixed actions) on binding precision,
  disentanglement score, and rollout prediction error. If active doesn't beat passive, agency buys nothing —
  diagnose before claiming a developmental result.
- **Monotone learning curves:** binding R², disentanglement (V2 diagonal-dominance), and prediction fidelity
  all rise with play, across the curriculum.
- **Agent-driven disentanglement:** the agent's OWN commanded translate-only / rotate-only actions drive the
  V2 factor×attribute matrix — a commanded rotation of a bar by a known angle must move ONLY the orientation
  decode; a translation ONLY position. (Validates pose + efference in a clean controllable setting.)
- **Transfer:** a playground-trained front-end transfers to the games (binding/coverage ≥ a from-scratch
  game-trained front-end) — proof it built *general* vision, not playground-specific tricks. Phase 0 stays
  here until this transfer holds.

---

# THE VALIDATION HARNESS (run on all 3 existing training sets — this is the headline deliverable)
Two probe targets: **(A) the emitted fields** `(p,o,π,e)` vs ground truth (accuracy), and **(B) the bound
32-d slot latent `z`** (encoding + disentanglement, since the binder mixes the fields and the predictor reads
`z`). Reuse the BFO decode methodology (ENCODED iff decode ≫ base rate).

## V1 — Per-(entity, attribute) encoding: does each slot carry each key attribute?
Linear-probe from the bound slot `z` to each attribute, per entity, per game. ENCODED iff ≫ base:
| attribute | probe / metric | base |
|---|---|---|
| position (x,y) | Ridge → px error / R² | mean predictor |
| orientation θ | Ridge → R² on [cos2θ,sin2θ] / angular err | shuffled |
| presence | LogReg → AP | event base rate |
| identity / appearance | classify track / re-id accuracy | 1/#entities |
| velocity | Ridge → R² | CV from window |
Per-game coverage: Breakout {ball,paddle}·{pos,vel,id}; Pong {ball,paddle,opp}·{pos,vel,id}; Combat
{player,enemy,shell}·{pos,vel,id,**orientation**,**presence(variable-count)**}. Report a per-game table
(the BFO continuant×quality scorecard, now from the learned latent).

## V2 — Disentanglement by single-factor INTERVENTION (the decisive test; the sim affords it)
Generate controlled clips that vary ONE ground-truth factor and hold the rest fixed; a disentangled slot
moves ONLY the matching attribute-decode:
- **translate-only** (move entity, no rotation) → position-decode tracks, **orientation-decode invariant**.
- **rotate-only** (Combat tank in place) → orientation-decode tracks, **position-decode invariant**.
- **spawn / despawn** → presence-decode tracks, surviving slots' attributes invariant.
- **appearance/colour-change** (use the Stage-0 soft-colour control: recolour an entity, geometry fixed) →
  identity/appearance-decode tracks, **position & orientation invariant**.
Build a **factor × attribute sensitivity matrix** `S[f,a] = Δ(decode of a) under intervention on f`.
**Disentanglement score = diagonal dominance** of `S` (each factor moves only its own attribute;
off-diagonal ≈ 0). This is the headline disentanglement number, per game.

## V3 — Cross-leakage / DCI-style completeness
Train probes from `z`→each factor; report a **DCI** triple: Disentanglement (each latent dim informs few
factors), Completeness (each factor read from few dims), Informativeness (decode accuracy). Secondary to V2's
intervention matrix but standard and comparable.

## V4 — Continuity with existing gates (so the learned front-end is a true drop-in)
On all 3 games: binding diagonal (ball→ball R²) + decorrelated separation gap (≥+0.30) + predictor beats CV
(2.7–12× Breakout, opponent-model Pong) + Combat variable-count shell binding — i.e. reproduce every gate the
per-game seeds passed, from the learned latent.

## V5 — Identity-through-crossing (the Combat wall, quantified)
On Combat, measure ID-switch rate through tank crossings vs blob-MOT, and the **prediction cost** of a swap
(should stay low — permutation-equivariant). Confirms the learned association beat the hand-built tracker on
the exact failure that motivated this build.

## V6 — Does the architecture improve through play? (Stage-4 headline; the "play like a baby" proof)
The Gate-4 battery: **active (curiosity-driven) vs passive (matched-budget) learning** on binding/
disentanglement/prediction; **monotone learning curves** across the curriculum; **agent-driven** translate-
only / rotate-only actions driving the V2 sensitivity matrix (commanded rotation moves only orientation,
translation only position); and **playground→games transfer** (≥ a from-scratch game-trained front-end).
This is the validation that the combined front-end+model *improves with experience*, not just fits a dataset.

---

# Self-supervised objective stack (consolidated — no labels)
1. Transport reconstruction (proposer). 2. Motion-saliency-weighted coverage (no cheap-entity sacrifice).
3. JEPA multi-step prediction. 4. Forward-backward cycle-consistency (association). 5. Contrastive re-id on
`e` (self-labelled from cycle-consistent tracks). 6. Decorrelation recipe + variance/covariance + presence
(anti-collapse). 7. Colour decorrelation (M1, fixed or whitening). 8. Predictive-feedback consistency (M3,
JEPA loss; precision gate is a hard constraint). 9. **Predictive residual `L_pred=‖ε‖²`** with `sg(Φ)` target
(Stage 3). 10. **Intrinsic reward = learning progress `dε/dt`** for the active playground policy (Stage 4) —
the curiosity drive; no external reward. Disentanglement is *probed*, but optionally *pressured* with a light
factor-decorrelation term between the emitted fields if V2 shows leakage.

# Collapse safety
Heatmap collapse → variance term + transport objective. Association swap/merge → cycle-consistency +
contrastive re-id. We avoid the worst collapse (iterative competition) by keeping the local read. Slots stay
structured → all probes apply. Report per-stage: slot-std (anti-collapse), align vs loss (training health).

# Risk + fallback
The genuine open risk is Stage 2: whether label-free cycle-consistency + contrastive re-id give ENOUGH
association signal to beat the hand-built seeds. **Fallback:** distill from the deterministic sim's oracle
tracks as a *teacher only* (never used at inference) — keeps deployment self-supervised while de-risking the
hardest learning problem.

# Report — `phase0/LEARNED_FRONTEND_REPORT.md`
- Per-stage gates (P0, 0–4) PASS/PARTIAL/FAIL.
- Stage P0: `ε`-sparsity / mover-concentration vs `Φ` (conv1 vs conv2).
- Stage 0: isoluminant dissociation + magno colour-blindness + colour ablation.
- V1 per-(entity,attribute) encoding tables, all 3 games. V2 factor×attribute sensitivity matrices +
  disentanglement (diagonal-dominance) scores, all 3 games. V3 DCI triples. V4 continuity gates. V5 crossing.
- **V6 play improvement:** active-vs-passive, learning curves, agent-driven disentanglement, playground→games
  transfer.
- Stage 3: dynamic-to-static energy gain; whether `ε` retires the residual-field `ρ`; collapse-guard status.
- Training health (slot-std, align/loss). The held-out-game generality result.
- Verdict: does ONE predictive, play-trained front-end replace the per-game seeds with disentangled,
  attribute-complete slots that *improve with experience*?

# Do NOT
- No iterative slot-attention for binding; no global attention at the feature-read stage; keep the local read.
- No per-game branch in the front-end; tune cross-game with a held-out game.
- No label use at inference (sim oracle is teacher-only, Stage-2 fallback).
- Do not skip the oracle-identity Gate 1 (it isolates precision from association — the whole attribution rests
  on it) or the PC precheck Gate P0 (it gates the whole predictive direction).
- Do NOT build the learned tracker (Stage 2) and the predictive loop (Stage 3) concurrently; do NOT turn on
  the active loop (Stage 4) before the feedforward front-end works (bad early policy → bad data → bad model).
- Do NOT fork the game sims/infra — `phase0/` reads phase1/phase2; the soft-colour + playground render options
  extend the shared sim.

# Persist
`phase0/` holds all new code (proposer, association, M1 transform, foveal sampler, top-down head `g`,
playground, validation harness) + `phase0/LEARNED_FRONTEND_REPORT.md`. Update `LEDGER.md`,
`SEED_ROBUSTNESS_REPORT.md`, memory. If Gate 3 + the disentanglement battery + Gate 4 (play improvement +
transfer) pass, mark the per-game-seed scaffold CLOSED and rewrite paper §2.2 to the single predictive,
play-trained front-end.
