# Research thread (self-contained): prove the loop-corrigibility / identifiability law

You are starting a fresh thread in the **Hypertrail World Model** project. This document is self-contained:
it gives you the project context, the precise empirical discovery that motivates the question, where every
relevant file and dataset lives, the theorem to prove, and the cheapest decisive experiment to run first.
**This is a THEORY + targeted-experiment thread — do not modify the production front-end/model.**

---

## 0. Project orientation (what this is)
The project builds an **entity-centric JEPA world model**: from pixels + actions it learns a structured latent
where each entity is a **slot** carrying named fields `(position, orientation, presence, identity/appearance)`.
Pipeline: CNN encoder → **conditional binder** (a *position-indexed local read*, NOT cross-attention) →
**relational predictor** (forecasts next slots) → readout. It is validated on three home-grown games:
**Breakout, Pong, Combat** (Combat = two top-down tanks that move, rotate, and fire — the hard game).

**Phase 0** (folder `phase0/`) is a learned, self-supervised **front-end**: pixels → dynamic structured slots.
It has three parts: a **proposer** (per-frame detection), a learned **associator** (identity over time), and a
**predictive-coding residual loop** (the world model predicts a feature map top-down; the front-end carries the
residual `ε = Φ − g(ẑ)`). Repo layout: `phase0/` (the front-end), `phase1/` + `phase2/` (model, games, sims,
prior experiments), `paper/` (the write-up).

---

## 1. How the issue was discovered (the narrative, with numbers)
1. **The wall is learned data association.** An earlier effort (phase 2) tried to unify the perception
   front-end across games and FAILED on one thing: binding precision through identity churn. A diagnostic
   (oracle-identity probe) showed it was **not** centroid precision — with correct identities, binding hit
   **+1.00**. A hand-built persistence-pin made churn *worse* (three variants all below the +0.49 baseline).
   Conclusion: the missing capability is **learned data association**.
2. **Phase 0 built it and it works.** The learned associator (`phase0/associator.py`, self-supervised:
   forward-backward cycle-consistency + contrastive re-id, motion-primary) cleared every decisive test, with
   **no oracle, no per-game tuning, no teacher fallback**: single-mover binding **+0.99** (vs the pin's +0.49),
   decorrelated multi-entity separation gaps **+0.62 … +1.23**, variable-count shells **+0.97**, and
   identical-tank **crossing ID-switch 19%** vs the hand-built tracker's 35–66%.
3. **Phase 0 then closed a predictive loop.** Stage 3 (`phase0/stage_3a.py`): the relational predictor renders a
   top-down prediction `g(ẑ)` of the conv1 feature map; the front-end carries the residual `ε = Φ − g(ẑ)`.
   A preserve-first gate passed (binding preserved; the residual *cancels static field structure*, ε/Φ ≈ 0.23
   on walls = 77% cancellation).
4. **THE KEY EXPERIMENT** (`phase0/closed_loop_crossing.py`): does closing
   perception→prediction→perception **amplify or dampen** association error at crossings? We fed the
   world-model's predicted positions `ẑ` as the associator's position prior (**CLOSED**) vs the associator's own
   constant-velocity prior (**OPEN**, the 19% feedforward baseline), on identical roaming tanks. The hope was
   that `ẑ` disambiguates a crossing — two tanks coincide in pixels but their predicted trajectories separate.
   **Result: CLOSED > OPEN — the loop AMPLIFIED crossing ID-switch 11→17%.** `ẑ` inherited the *same*
   identical-object ambiguity *plus* the binder's swap, so it could only entrench. A confidence/precision gate
   could not rescue it, because **an identical-object swap is a *confident* error** (the swapped predictions
   decode apart cleanly — nothing looks uncertain).
5. **The architectural conclusion (banked).** The predictive loop **refines the READ** (binding / where /
   surprise / field-resolution) but must **NOT close into IDENTITY** (association). `ε → binder` ✓;
   `ẑ → association` ✗. Perception-of-properties is **loop-corrigible**; identity-assignment among **identical**
   entities is **not**.

**This thread's job:** prove that #5 is not a tuning accident but a **structural identifiability law**, state
the exact conditions under which identity *does* become corrigible, and validate the theory on the existing
Combat data.

---

## 2. Where everything is (files & data — verify against current code before quoting)
**The experiment + models (Phase 0, folder `phase0/`):**
- `closed_loop_crossing.py` — **THE harness that produced 11→17%** (CLOSED `ẑ`-prior vs OPEN CV prior, crossing
  ID-switch on identical tanks). *This is your primary experimental tool — extend it.*
- `associator.py` + `associator.pt` + `train_associator.py` — the learned associator (Stage 2 / the identity
  mechanism at the center of the result).
- `proposer.py` + `proposer.pt` — the per-frame detector (Stage 1).
- `stage_3a.py` — the predictive-coding loop (top-down head `g`, residual `ε`).
- `gate2.py`, `gate2_breadth.py` — association validation (decorrelated separation, crossings) with the numbers.
- `softcolor.py` + `m1_opponency.py` — **soft-colour rendering + opponent transform. THIS IS YOUR SYMMETRY KNOB**
  (recolour the two tanks distinctly to break exchangeability — see §4).
- `LEARNED_FRONTEND_REPORT.md`, `PLAN.md` — status + all numbers.

**The data + world model (phase1/phase2):**
- `phase2/sim/combat.py` — the Combat simulator; **the two tanks are IDENTICAL** (the exchangeable entities that
  make identity non-identifiable — the crux of the theorem).
- `phase2/portability/combat_episodes.py` — episode generator: `ce.episode(seed, policy="aim")` →
  `frames, tank_positions, headings, actions, shells` (ground-truth tank tracks for measuring ID-switch).
- `phase2/portability/combat_vc_ori.py` — loads the trained Combat world model (`_model`, `CKPT`) used as `g`/
  predictor in `closed_loop_crossing.py`.
- `phase1/jepa/models.py` — encoder, conditional binder (the position-indexed read), relational predictor.

**The design context:**
- `phase2/prompts/design_learned_structured_slot_frontend.md` — the front-end design; see its **"LOOP SCOPE"**
  note (the banked `ε→binder` / `ẑ→association` result this thread formalizes).

Start by reading `closed_loop_crossing.py`, `associator.py`, and `LEARNED_FRONTEND_REPORT.md`, then run
`closed_loop_crossing.py` to reproduce the 11→17% (CLOSED vs OPEN) for yourself.

---

## 3. The theorem to prove
**One-line idea:** *Corrigible ⟺ identifiable ⟺ the predictive objective has positive curvature (positive
Fisher information) in that direction.* Position moves the rendered image → positive Fisher info → corrigible.
Relabeling two **identical** entities leaves the rendered image invariant → the objective is **symmetric** →
**zero Fisher information** along the relabeling orbit (singular FIM) → non-identifiable → non-corrigible.
Identity-among-identicals is the **label-switching symmetry** of a mixture/slot likelihood; the loop is a
gradient flow that cannot cross between the symmetric modes.

**Formal objects to define:** generative renderer `g`: slot config → feature map, with config =
continuous states `θ=(p_k,pose_k,app_k)` ⊕ discrete assignment `π∈S_N`; residual energy
`L(θ,π)=‖Φ − g(θ,π)‖²`; the loop as gradient-like dynamics / a fixed-point map on `L` (formalize the actual
ε-feedback update as approximate gradient descent on `L` — and state the approximation). **Exchangeability:**
entities i,j identical iff `g(θ, τ_ij∘π) = g(θ,π)` (swapping their generative params leaves `g` invariant).

**Target theorems:**
- **T1 (identity non-corrigibility = label-switching symmetry).** Exchangeable i,j ⇒ `L` is `τ_ij`-invariant ⇒
  the FIM is singular along the orbit, the swapped config has identical loss and is a stable fixed point with no
  restoring gradient. Identity is non-corrigible.
- **T2 (property corrigibility = positive Fisher info).** `g` locally injective in a continuous state `θ_k` ⇒
  `∂²L/∂θ_k²ᵀ` PD near truth ⇒ the loop is a local contraction toward `θ_k*`, rate set by the Fisher
  eigenvalues. Position/pose/appearance are corrigible, with a quantifiable basin.
- **T3 (the exact symmetry-breaking condition — when identity BECOMES corrigible).** The `τ_ij` symmetry breaks,
  and identity becomes corrigible, iff the entities are distinguishable in the data the loss sees — by
  **appearance** (`app_i≠app_j`) OR by **trajectory within the prediction horizon** (predicted futures differ).
  This is the precise statement of "spatiotemporal continuity primary, appearance secondary."
- **T4 (crossing = identifiability bifurcation).** Away from a crossing, distinct trajectories break the
  symmetry → identity Fisher-eigenvalue > 0 (locally corrigible). **At a crossing trajectories coincide → the
  symmetry is restored → that eigenvalue passes through zero → a swap occurs at zero cost; post-crossing the
  symmetry re-breaks but locks the *swapped* mode.** Precise account of the crossing wall and of why the loop
  *amplifies* it.
- **T5 (prescriptive corollary).** Feedback should route only to positive-Fisher (corrigible) DOF — the read —
  never to the symmetry orbit (identity). A confidence gate cannot recover the loop into identity, because along
  a symmetry direction the likelihood (hence any confidence) is flat — the swap is high-confidence by
  construction.

**Tools (cite/adapt, don't reinvent):** Fisher information & identifiability (singular FIM = non-estimable,
Cramér–Rao); **label-switching / permutation symmetry of mixture likelihoods** (this *is* T1 in a sister
setting); observability (identity-through-time as an observability question); linear stability / Morse theory of
the loop map (Hessian = Fisher; zero eigenvalue = symmetry = entrench; eigenvalue crossing zero = bifurcation,
T4); data-processing (a deterministic feedback map can't create Fisher info the observation lacks).

---

## 4. The decisive experiment to run FIRST (T3 — turn the theorem into a knob)
`closed_loop_crossing.py` already measures crossing ID-switch CLOSED (`ẑ`-fed) vs OPEN on **identical** tanks
(→ the 11→17% amplification). **Extend it to break the symmetry** and test T3:
- Use `softcolor.render_soft` (+ `m1_opponency`) to give the two tanks **distinct hues** (and, as a second arm,
  **distinct speeds**), geometry otherwise unchanged.
- **Prediction (T3):** when the tanks are distinguishable, the `τ_ij` symmetry breaks → the identity
  Fisher-eigenvalue becomes positive → crossing ID-switch should **drop**, and CLOSED (`ẑ`-fed) should **stop
  hurting** (and may now help). On identical tanks CLOSED>OPEN (entrench); on distinct tanks CLOSED≤OPEN.
- **Direct symmetry check (T1):** compute `L` for the correct vs swapped assignment. On identical tanks the gap
  should be ≈0 (a flat symmetry direction); on distinct-coloured tanks the gap should open. Confidence/precision
  should be uninformative in the identical case (the "confident swap").
- **T4:** track trajectory-separation (a proxy for the identity Fisher-eigenvalue) through a crossing and show
  swaps occur exactly where it dips to zero.
- **T2:** measure the position-correction contraction rate under the live ε-loop; compare to the predicted
  Fisher/Hessian eigenvalue.

This is the cheapest path from conjecture to evidence; **run the colour/speed knob early — if making tanks
distinguishable does NOT restore identity-corrigibility, the symmetry story is incomplete (falsification).**

---

## 5. Deliverable
`phase2/theory/loop_corrigibility.{md,tex}`: definitions, T1–T5 with proofs (or rigorous sketches + the precise
open conditions), the four empirical validations against the phase-0 numbers (especially the §4 colour/speed
experiment), and a paper-section draft: *"Where predictive coding helps and hurts in entity-centric models: a
corrigibility / identifiability law."* Cross-link the design doc's "loop scope" note.

## 6. Honest scope
This is a **conjecture with a strong proof strategy**, not a finished theorem. The real formal work: (i)
formalize the ε-loop update as gradient / fixed-point dynamics on `L` (the step that makes T1–T4 rigorous rather
than analogical); (ii) the exact regularity conditions on `g` for T2; (iii) make T3's "within the prediction
horizon" quantitative. Do NOT change the production model. The empirical knob in §4 is the guard against a
vacuous or over-strong claim — run it before committing to the proofs.
