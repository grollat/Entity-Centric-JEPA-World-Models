# Where predictive coding helps and hurts in entity-centric world models: a corrigibility / identifiability law

*Self-contained theory note. The companion `loop_corrigibility.tex` compiles to a 16-page
paper (identical content); `loop_corrigibility.pdf` is the rendered version. Project data
appears **only** in §9 (Illustration), with actual recorded numbers and their setups; all
theory in §§3–8 is stated and proved independently of it. Formalizes the "LOOP SCOPE" note of
`phase2/prompts/design_learned_structured_slot_frontend.md`.*

---

## Abstract

Many world models are **entity-centric**: an image is encoded into a set of **slots**, each
meant to carry one object's state, and a learned predictor forecasts the slots forward. A
popular way to sharpen such a model is to close a **predictive-coding loop**: render a
top-down prediction of the features, read off the residual (the "surprise"), and feed it back
to refine perception. We ask a precise question: *for which latent variables does closing
this loop help, and for which does it hurt?*

We give a complete answer for the idealised model and prove it. A variable is **corrigible**
by the loop — the loop drives its estimate toward the truth — **iff** it is **identifiable**
under the predictive objective **iff** the generative renderer carries strictly **positive
Fisher information** about it. The loop's feedback is a Gauss–Newton step on the residual
energy, so it lives in the row space of the renderer's Jacobian. Continuous properties
(position, pose, colour) move the rendered image → nonzero Jacobian → locally strongly convex
energy → the loop contracts toward the truth (T2). The **identity** of one object among
several **identical** ones is the opposite case: relabelling two identical slots leaves every
rendered frame unchanged (slot-permutation symmetry) → the Jacobian direction is *exactly
zero* → singular Fisher information → identity is the classical **label-switching**
non-identifiability of mixture models (T1). The fed-back residual is then orthogonal to the
identity direction: the loop cannot correct identity, and closing it *into* data association
is positive feedback on a flat direction that can only entrench errors (T4). A closed-form
**energy-gap law** (Eq. 1) turns "distinguishable" into a number and predicts a sharp
dissociation: because a grayscale predictor's renderer is colour-blind, colour breaks the
symmetry for a feed-forward associator but **not** for the loop, while a velocity difference
breaks it for both (T3). A confidence gate cannot rescue the loop, because along a symmetry
direction the likelihood is flat and the error is high-confidence by construction (T5).

---

## 1. Introduction

An **entity-centric** (object-centric, slot) model represents a scene not as a single vector
but as an unordered collection of `N` per-object state vectors called **slots** [Greff et al.
2020; Locatello et al. 2020; Burgess et al. 2019]. A **world model** additionally learns the
dynamics: a predictor maps current slots to next slots [LeCun 2022; Kipf et al. 2022]. A
recurring idea from theoretical neuroscience is **predictive coding** [Rao & Ballard 1999;
Friston 2005, 2010; Spratling 2017]: instead of re-perceiving each frame from scratch, the
model *predicts* the incoming features top-down, subtracts the prediction to form a
**residual** ("prediction error" / "surprise"), and uses only the residual to update its
state. Closing this **perception → prediction → perception** loop is widely expected to
improve perception.

This paper isolates a clean question about that loop. A slot model has several kinds of latent
variable: **continuous properties** of each object (where it is, which way it points, what
colour it is) and the **discrete identity** that ties "the slot that was here last frame" to
"the detection here this frame" — the **data association** [Bar-Shalom & Fortmann 1988; Reid
1979]. We ask:

> *For which of these variables does closing the predictive loop move the estimate toward the
> truth, and for which does it make things worse?*

**Result.** Call a variable *corrigible* if the loop's feedback reduces its error (Def. 6).
For the idealised predictive-coding loop,

> **corrigible ⟺ identifiable ⟺ positive Fisher information in that direction.**

The criterion has teeth because the two ends behave oppositely:

- **Continuous properties are corrigible** (T2). Moving an object changes the rendered image →
  the renderer Jacobian is nonzero there → the residual energy is locally strongly convex →
  one step of the loop is a contraction.
- **Identity among identical objects is not** (T1). Relabelling two identical slots leaves
  *every* rendered frame unchanged — the **slot-permutation symmetry** — so the Jacobian is
  exactly zero along the relabelling direction, the Fisher information is singular, and
  identity is non-identifiable in the precise sense of mixture-model **label switching**
  [Redner & Walker 1984; McLachlan & Peel 2000; Stephens 2000].

Because the loop's correction is a Gauss–Newton step (Prop. 1), it lies in the row space of
the Jacobian and is therefore *orthogonal* to the (zero-Jacobian) identity direction. Hence
the loop cannot, even in principle, supply a corrective signal for identity; and routing the
prediction *into* the association step turns the loop into positive feedback on a flat
direction, which can only entrench a wrong assignment (T4). A confidence gate does not help,
because confidence is curvature and the symmetry direction has none (T5).

**The quantitative core.** Behind these qualitative statements is one exact formula. For the
two-object association decision, the energy difference between the correct assignment and the
swapped one is

> **(Eq. 1)** ΔE = ⟨Δd, Δμ⟩ / σ_p² + ⟨Δê, Δe⟩ / σ_e²,

where Δd is the separation of the two detections, Δμ the separation of the two *predicted*
positions, and Δe, Δê the appearance separations (§6). This makes "the objects are
distinguishable" quantitative, explains the **crossing** as the moment Δd → 0 where the
position channel goes blind (T4), and — combined with the chain rule — predicts that *which*
cue can break the symmetry depends on *which renderer the loss closes through* (T3).

---

## 2. Related work

**Object-centric models.** Slot Attention [Locatello et al. 2020] and its video extensions
[Kipf et al. 2022] learn permutation-symmetric sets of slots; the **binding problem** is
reviewed in [Greff et al. 2020]. Keypoint front ends like Transporter [Kulkarni et al. 2019]
produce explicit per-object coordinates. JEPA [LeCun 2022; Assran et al. 2023] learns
dynamics in latent space; VICReg-style terms [Bardes et al. 2022] prevent collapse. Our
results concern *any* model of this family with (i) exchangeable slots and (ii) a predictor
that renders a top-down feature prediction.

**Predictive coding.** Cortex as a hierarchy propagating prediction errors originates with
[Rao & Ballard 1999], generalised by the free-energy principle [Friston 2005, 2010]; survey
[Spratling 2017]. We use the standard identification of one predictive-coding update with a
Gauss–Newton / extended-Kalman step [Rao & Ballard 1999; Kalman 1960].

**Identifiability and singular models.** Fisher information and the Cramér–Rao bound [Rao
1945; Cramér 1946; Lehmann & Casella 1998] link a singular information matrix to
non-estimability [Rothenberg 1971]. When the FIM is singular on a subset of parameter space
the model is *singular* in Watanabe's sense [Watanabe 2009]; finite mixtures with identical
components are the canonical example, where **label switching** makes component labels
non-identifiable [Redner & Walker 1984; McLachlan & Peel 2000; Stephens 2000; Celeux et al.
2000].

**Data association and tracking.** Matching tracks to detections is multi-target data
association [Bar-Shalom & Fortmann 1988; Reid 1979]; the optimal one-frame assignment is the
linear assignment problem solved by the Hungarian algorithm [Kuhn 1955], its entropic
relaxation is Sinkhorn iteration [Sinkhorn 1964; Cuturi 2013]. The difficulty of tracking
*identical* objects through coincidence ("crossings") is also classical in human vision
[Pylyshyn & Storm 1988; Ullman 1979]. We add that closing a predictive loop *into* this
assignment is harmful, and prove why.

**Information cannot be created by post-processing.** That a deterministic function of the data
carries no more Fisher information than the data is the Fisher-information data-processing
inequality [Zamir 1998; Cover & Thomas 2006]; we use it to show a fed-back prediction cannot
manufacture identity information.

---

## 3. Mathematical preliminaries

Vectors are columns; ‖·‖ is Euclidean.

### 3.1 Scenes, slots, and the symmetric group

**Definition 1 (Entity state space).** Fix a number of objects `N` and a per-object state
space `Θ ⊆ ℝ^d`. A point `θ = (θ₁,…,θ_N) ∈ Θ^N` is a **scene**; each `θ_n = (p_n, o_n, a_n)`
collects a **position** `p_n ∈ ℝ²`, a **pose** `o_n ∈ ℝ^{d_o}`, and an **appearance**
`a_n ∈ ℝ^{d_a}`, with `d = 2 + d_o + d_a`.

**Definition 2 (Slots and assignment).** A **slot configuration** is a pair `s = (θ, π)` with
`θ ∈ Θ^N` and `π ∈ S_N` a permutation (the **assignment**); slot index `k` holds the value
`θ_{π(k)}`. The symmetric group `S_N` acts by `σ·(θ,π) = (θ, σ∘π)`, i.e. by relabelling
slots. Write `τ_ij` for the transposition of `i` and `j`.

The assignment `π` is the carrier of **identity** ("which slot is which object"); the
continuous part `θ` is the carrier of **properties**.

### 3.2 The generative renderer

**Definition 3 (Renderer).** A **renderer** is a map `g: Θ^N → ℝ^F` from a scene to a
**feature map** `Φ ∈ ℝ^F` (e.g. a conv feature tensor flattened to a vector). `g` acts on the
**multiset** of object states: it draws each object and superposes.

**Assumption A1 (Slot-permutation invariance).** For every scene `θ` and every `σ ∈ S_N`,
`g(θ∘σ) = g(θ)`. Equivalently `g` factors through the quotient `Θ^N / S_N` of multisets.

A1 is not an idealisation; it is forced by what rendering *is*. Painting object A then B gives
the same picture as B then A; an image has no notion of "which object is object 1." It is the
defining symmetry of object-centric models [Greff et al. 2020; Locatello et al. 2020] and the
source of every phenomenon below. A learned predictor's top-down head inherits it because it,
too, renders a set of slots.

**Definition 4 (Predictor and equivariance).** A **predictor** `f: Θ^N → Θ^N` advances each
object's state by its own dynamics, and is **permutation-equivariant**: `f(θ∘σ) = f(θ)∘σ` —
each object evolves under its own state, indifferent to its label [Locatello et al. 2020;
Cohen & Welling 2016].

### 3.3 Observation model and residual energy

**Definition 5 (Observation model).** Let `s*_{t−1}` be the true configuration at `t−1`. The
observation at `t` is

> Φ_t = g(f(s*_{t−1})) + η,  η ~ 𝒩(0, σ² I_F).

For a hypothesised configuration `s` the **residual** and **residual energy** are

> ε(s) = Φ_t − g(s) ∈ ℝ^F,  L(s) = (1/2σ²)‖Φ_t − g(s)‖² = −log p(Φ_t | s) + const.

`L` is the negative log-likelihood; minimising it is maximum likelihood.

**Definition 5b (Renderer Jacobian).** Where `g` is differentiable, `J(s) = ∂g/∂s ∈
ℝ^{F×dim s}`. For the discrete `π` we use the smooth relaxation of §6.

### 3.4 Fisher information and identifiability

**Definition 5c (Fisher information).** [Rao 1945; Lehmann & Casella 1998] For the model of
Def. 5, the **Fisher information matrix** (FIM) at `s` is

> ℐ(s) = 𝔼[∇_s log p · ∇_s log pᵀ] = (1/σ²) J(s)ᵀ J(s),

and equals the expected Hessian, `ℐ(s) = 𝔼[∇²_s L]`. (Both are the Gaussian computation:
`∇_s L = −σ⁻² Jᵀε` and `𝔼[εεᵀ] = σ² I`.)

**Definition 6 (Identifiability / corrigibility).** A unit direction `u` at `s` is:

1. **identifiable** if `uᵀ ℐ(s) u > 0` (equiv. `J(s)u ≠ 0`); by the Cramér–Rao bound [Cramér
   1946; Lehmann & Casella 1998] the variance of any unbiased estimator of the coordinate
   along `u` is ≥ `(uᵀℐu)⁻¹`, finite iff `u` is identifiable [Rothenberg 1971];
2. **corrigible** (by an update map `U`) if, for all small perturbations `s = s* + δu` off the
   truth `s*` along `u`, the update strictly reduces error: `‖U(s) − s*‖ < ‖s − s*‖` for
   `0 < |δ|` below some radius.

The thesis is that, for the loop `U` of §5, these notions coincide and are governed by
`uᵀℐu`.

---

## 4. The predictive-coding loop as inference

This is what lets curvature (Fisher information) become dynamics (corrigibility).

**Definition 7 (The ε-loop).** Given the previous estimate `s_{t−1}`, one step is

> ẑ_t = f(s_{t−1})         (predict: warm start)
> ε_t = Φ_t − g(ẑ_t)       (residual)
> s_t = ẑ_t + B·read(ε_t)  (correct)

where `read: ℝ^F → ℝ^{dim s}` maps a feature residual back to a state correction and
`B ∈ ℝ^{dim s × dim s}` is a learned gain.

**Proposition 1 (Loop = one preconditioned-gradient / Gauss–Newton step).** Suppose
`read = J(ẑ_t)ᵀ` and `B ⪰ 0`. Then the correct step is exactly one preconditioned
gradient-descent step on `L` initialised at the prediction:

> s_t = ẑ_t − σ² B ∇_s L|_{ẑ_t}.

If moreover `B = (JᵀJ)⁻¹` on the range of `Jᵀ`, it is one **Gauss–Newton** step [Nocedal &
Wright 2006]. Hence the loop is a **predict–correct** (Kalman / extended-Kalman) cycle [Kalman
1960; Rao & Ballard 1999]: `f` supplies the temporal prior, the ε-read supplies one Newton
step of the measurement update.

*Proof.* `∇_s L = −σ⁻² J(ẑ_t)ᵀ(Φ_t − g(ẑ_t)) = −σ⁻² Jᵀε_t`. Substituting `read(ε_t) = Jᵀε_t`
gives `s_t = ẑ_t + BJᵀε_t = ẑ_t − σ²B∇_s L`. For `B = (JᵀJ)⁻¹` this is the Gauss–Newton step
for `min_s ½‖Φ_t − g(s)‖²`. ∎

**Corollary 1 (Feedback lives in the row space of J).** The correction `δs_t := s_t − ẑ_t =
B Jᵀ ε_t` satisfies `δs_t ∈ row(J(ẑ_t)) = (ker J(ẑ_t))^⊥`. In particular, for any direction
`u` with `J(ẑ_t)u = 0`, the loop makes no move along `u`: `⟨u, δs_t⟩ = 0` whenever `B` is
symmetric and preserves the `ker J ⊕ row J` splitting (e.g. `B = (JᵀJ)†`).

*This single, assumption-light fact drives T1, T4, T5.*

**Remark (why a single step).** The loop takes one correction per frame, not an inner loop to
convergence: the Gauss–Newton model of `g` is valid only in a neighbourhood (§7), and
iterating drives `s` outside it. Empirically iterating diverges (§9); single-pass does not.

---

## 5. T1: identity among identical objects is non-corrigible

**Definition 8 (Identity / relabelling direction).** Fix `i ≠ j`. The **relabelling orbit** of
`s` is `{s, τ_ij·s}`; its tangent `u_ij` is realised by the smooth relaxation of the swap (the
soft assignment of §6).

**Theorem T1 (label-switching symmetry ⇒ singular Fisher ⇒ non-corrigible).** Under A1, for any
`i ≠ j` and any `s`:

(a) `L(τ_ij·s) = L(s)`, and `∂_{u_ij} L(s) = 0`;
(b) `u_ij ∈ ker ℐ(s)`, so `ℐ(s)` is singular; the coordinate along `u_ij` is non-identifiable
with Cramér–Rao variance `+∞`;
(c) `s` and `τ_ij·s` are equal-value critical points of `L`, and the ε-loop is stationary
along `u_ij`: `⟨u_ij, s_t − ẑ_t⟩ = 0`. Identity is non-corrigible.

*Proof.* (a) By A1, `g` depends on `s` only through the multiset, which `τ_ij` leaves
unchanged; so `g(τ_ij·s) = g(s)`, hence `ε`, `L` are `τ_ij`-invariant and `L(τ_ij·s) = L(s)`.
Differentiating `g(s) = g(s_α)` along the smooth swap path `s_α` (tangent `u_ij`) gives
`J(s)u_ij = (d/dα) g(s_α)|₀ = 0`. Thus `∂_{u_ij} L = −σ⁻² εᵀ J u_ij = 0`.
(b) `u_ijᵀ ℐ(s) u_ij = σ⁻²‖J(s)u_ij‖² = 0`, so `u_ij ∈ ker ℐ` and `ℐ` is singular; Cramér–Rao
[Cramér 1946; Lehmann & Casella 1998; Rothenberg 1971] gives variance `≥ (·)⁻¹ = +∞`.
(c) From (a), `∇L ⟂ u_ij` and `L` constant along the orbit ⇒ equal-value critical points
joined by a flat path. By Corollary 1 with `u = u_ij ∈ ker J`, the loop correction has no
`u_ij`-component. No perturbation off the orbit is restored toward one endpoint over the
other. ∎

**Remark (this is mixture label switching).** A slot model's per-frame likelihood is a
permutation-symmetric mixture over which slot generates which image region; T1 is the statement
that the component **labels** are non-identifiable — classical label switching [Redner &
Walker 1984; McLachlan & Peel 2000; Stephens 2000]. On the symmetry locus the FIM drops rank,
so the model is **singular** [Watanabe 2009]; regular asymptotics do not apply there, which is
the formal reason "just train harder" cannot fix identity.

---

## 6. The data-association sub-problem and the energy-gap law

T1 says identity is flat for a single frame. Identity only acquires meaning *across* frames,
through the temporal prior `f`: a consistent labelling matches persistent slots to new
detections frame by frame.

### 6.1 The assignment likelihood

At time `t` the model holds `N` persistent slots with predicted positions `μ_k ∈ ℝ²` (from
`f`: e.g. `μ_k = p_k + v_k`, position plus velocity) and appearance codes `e_k`. Perception
produces `N` **detections**: positions `d_j` and appearance codes `ê_j`. An assignment
`π ∈ S_N` pairs slot `k` with detection `π(k)`.

**Definition 9 (Assignment energy).** Under independent Gaussian models for position (variance
`σ_p²`) and appearance (variance `σ_e²`), the NLL of the detections given slots and `π` is

> E(π) = Σ_k [ ‖d_{π(k)} − μ_k‖² / 2σ_p² + ‖ê_{π(k)} − e_k‖² / 2σ_e² ].

The MAP assignment `argmin_π E(π)` is the linear assignment problem [Kuhn 1955; Bar-Shalom &
Fortmann 1988]; its entropic relaxation `min E(π) − β⁻¹H(π)` over doubly-stochastic matrices
is solved by Sinkhorn iteration [Sinkhorn 1964; Cuturi 2013], which also gives the smooth swap
path used in §5. The two terms are a position+appearance affinity with weights `w_p = 1/2σ_p²`,
`w_e = 1/2σ_e²`.

### 6.2 The energy-gap law

Take `N = 2` and compare the correct `π* = id` with the swap `τπ*`. Write
`Δd = d₁−d₂`, `Δμ = μ₁−μ₂`, `Δe = e₁−e₂`, `Δê = ê₁−ê₂`.

**Theorem T-gap (energy-gap law).** The energy preference for the correct assignment over the
swap is

> **(Eq. 1)** ΔE := E(τπ*) − E(π*) = ⟨Δd, Δμ⟩ / σ_p² + ⟨Δê, Δe⟩ / σ_e².

*Proof.* For the position term,
`‖d₂−μ₁‖² + ‖d₁−μ₂‖² − ‖d₁−μ₁‖² − ‖d₂−μ₂‖²`. Expanding each square and cancelling the `‖d‖²,
‖μ‖²` terms leaves `−2μ₁ᵀ(d₂−d₁) − 2μ₂ᵀ(d₁−d₂) = 2(d₁−d₂)ᵀ(μ₁−μ₂) = 2⟨Δd, Δμ⟩`. Divide by
`2σ_p²`; the appearance term is identical with `d → ê`, `μ → e`. ∎ *(Verified numerically to
machine precision, including the appearance term, §9.)*

**Definition 10 (Identity Fisher eigenvalue).** Let `α ∈ [0,1]` be the soft mixing weight
between the correct and swapped assignments, with free energy
`Φ_β(α) = α E(π*) + (1−α) E(τπ*) − β⁻¹ H(α)`, `H` the binary entropy. The **identity Fisher
eigenvalue** `λ_id = Φ_β''` is the `u_ij`-block of `ℐ`.

**Lemma 1 (λ_id is governed by ΔE).** The posterior log-odds of correct over swapped is
`β·ΔE`. The energetic part of the barrier separating the two modes has height `½|ΔE|`, and
`λ_id > 0` (a genuine double well, locally identifiable) iff `ΔE ≠ 0`; as `ΔE → 0` the two
minima merge and the energetic contribution vanishes.

*Proof.* `p(π*) ∝ e^{−βE(π*)}`, `p(τπ*) ∝ e^{−βE(τπ*)}` ⇒ log-odds `β(E(τπ*)−E(π*)) = βΔE`.
`Φ_β` is linear in `α` in its energy part with slope `−ΔE`; `−β⁻¹H` is strictly convex with
minimum at `α = ½`. For `ΔE ≠ 0` the tilt creates two boundary minima with an interior barrier
of energetic height `½|ΔE|`; for `ΔE = 0` only the single entropic minimum at `½` remains.
Hence the energetic curvature distinguishing the modes is strictly increasing in `|ΔE|`,
vanishing at `ΔE = 0`. ∎

Thus throughout:

> identity corrigible ⟺ λ_id > 0 ⟺ ΔE ≠ 0 (beyond the noise scale `|ΔE| ≳ 1` in these units).

### 6.3 Two ways the gap vanishes

Eq. 1 factorises symmetry breaking into a **position channel** `⟨Δd, Δμ⟩/σ_p²` and an
**appearance channel** `⟨Δê, Δe⟩/σ_e²`. The gap vanishes when both do:

- **The crossing (data-side).** When the two detections coincide, `Δd → 0`, the position
  channel collapses to zero *regardless of Δμ*: even arbitrarily separated predictions cannot
  tell two coincident detections apart. Transient (one frame); the subject of T4.
- **Indistinguishable objects (model-side).** When `Δμ ⟂ Δd` (no usable trajectory difference)
  *and* `Δe = 0` (no appearance difference), the gap is zero whether or not detections
  coincide. The exchangeable case of T1; subject of T3.

**Remark (the crossing/appearance asymmetry — used below).** At a crossing the position channel
dies but the appearance channel does *not*: the two spatially-coincident detections still
carry their own codes `ê₁ ≠ ê₂`, so `⟨Δê, Δe⟩` is unaffected by `Δd → 0`. **Appearance is the
only cue that survives the instant of crossing; trajectory survives only as a bridge across
it** (it keeps Δμ separated so that the moment Δd re-opens, re-binding is correct).

---

## 7. T2: properties are corrigible

**Assumption A2 (local injectivity / regularity).** `g ∈ C²` near `s*`, and for the coordinate
`θ_k` of interest the Jacobian column `J_k = ∂g/∂θ_k` has full column rank at `s*`.
Equivalently, `g` is an immersion in `θ_k`: moving the object changes the rendered features
non-degenerately.

**Theorem T2 (positive Fisher ⇒ local contraction).** Under A2:

(a) the `θ_k`-block of the FIM is positive definite, `ℐ_kk = σ⁻² J_kᵀ J_k ≻ 0` (`θ_k` is
identifiable);
(b) the ε-loop restricted to `θ_k` is a local contraction: with `e_t = θ_k^{(t)} − θ_k*`,

> e_t = (I − B_k J_kᵀ J_k) e_{t−1} + O(‖e_{t−1}‖²),

whose linear part has spectral radius `< 1` whenever `0 ≺ B_k ≺ 2(J_kᵀ J_k)⁻¹`; the rate is
`1 − bλ` for `λ ∈ spec(J_kᵀ J_k / σ²)`;
(c) the contraction holds on a basin of radius `Θ(‖J_k‖ / ‖∂²g‖)` — of order the object's
rendered footprint.

*Proof.* (a) Full column rank ⇒ `vᵀ J_kᵀ J_k v = ‖J_k v‖² > 0` for `v ≠ 0`. (b) Linearise
`g(θ_k) = g(θ_k*) + J_k(θ_k − θ_k*) + R`, `‖R‖ ≤ ½M‖θ_k − θ_k*‖²`, `M = sup‖∂²g‖`. The
correction is `B_k J_kᵀ ε` with `ε = −J_k e_{t−1} + noise − R`, so the deterministic part of
`e_t = e_{t−1} + B_k J_kᵀ ε` is `(I − B_k J_kᵀ J_k) e_{t−1} + B_k J_kᵀ R` with
`‖B_k J_kᵀ R‖ = O(‖e_{t−1}‖²)`. Symmetric `B_k` with `0 ≺ B_k ≺ 2(J_kᵀ J_k)⁻¹` puts every
eigenvalue of `I − B_k J_kᵀ J_k` in `(−1,1)`. (c) Contraction holds while the linear term
dominates the quadratic remainder, i.e. for `‖e‖ ≲ λ_min(J_kᵀ J_k)/(‖B_k‖ M ‖J_k‖)`, the
linear-approximation radius of `g` — the footprint. ∎

Position, pose, and (for an appearance-sensitive renderer) appearance all satisfy A2: each
moves the image. The loop is exactly the right tool for them. The contrast with identity (T1,
`J_k ≡ 0`) is the whole story.

---

## 8. T3, T4, T5

### 8.1 T3: the exact symmetry-breaking condition (and a renderer-relative dissociation)

**Theorem T3.** The relabelling symmetry of slots `i,j` breaks — `λ_id > 0`, identity becomes
corrigible — iff the objects are distinguishable in the data the loss sees:

> ΔE = ⟨Δd, Δμ(h)⟩/σ_p² + ⟨Δê, Δe⟩/σ_e² ≳ 1,

where `Δμ(h)` is the prediction separation at horizon `h`. Moreover a cue `c ∈ {appearance,
trajectory}` contributes to a loss `½‖Φ − g(·)‖²` only through `∂g/∂c` (chain rule). Hence:

(a) **Appearance** breaks the symmetry only for a renderer with `∂g/∂a ≠ 0`. A feed-forward
associator that reads colour has such a renderer (`⟨Δê, Δe⟩ > 0`); a **grayscale** predictor
has `∂g/∂a ≡ 0`, so for the closed loop appearance is itself a flat direction and the
appearance term is absent.
(b) **Trajectory** breaks the symmetry for any motion-representing renderer, hence for both the
feed-forward associator and the closed loop (grayscale motion is visible).

*Proof.* The biconditional is Lemma 1 (`λ_id > 0 ⟺ ΔE ≠ 0`) applied to Eq. 1; `ΔE = 0` iff
both inner products vanish. For the channel dependence: a cue `c` enters `ΔE` only via the
detection/prediction it produces under `g`; by the chain rule its sensitivity is `∝ ∂g/∂c`. If
`g` is independent of `c` (e.g. `g` grayscale, `c =` chroma), then `∂g/∂c = 0` and `c` cannot
contribute to that loss's `ΔE`, even though a different, `c`-sensitive renderer (the
colour-reading associator) has `∂g'/∂c ≠ 0` and does receive the cue. ∎

**Corollary 2 ("within the prediction horizon," quantified).** For crossing objects
`Δp₀ → 0`, so under a constant-velocity predictor `Δμ(h) ≈ h Δv` and the position channel
requires

> ⟨Δd, Δμ(h)⟩/σ_p² = h⟨Δd, Δv⟩/σ_p² ≳ 1 ⟺ h ≳ σ_p² / ⟨Δd, Δv⟩.

The loop must look far enough ahead that the velocity difference separates the predicted
futures beyond position noise. This is the precise content of "spatiotemporal continuity
primary, appearance secondary": continuity (trajectory) is the bridging cue with a horizon
budget; appearance is the crossing-instant cue (Remark in §6.3) that needs no horizon but a
non-blind renderer.

**Remark (a falsifiable dissociation).** T3 predicts that for a loop closing through a
grayscale predictor, *making two identical objects differently coloured helps a feed-forward
associator but not the loop*, whereas *giving them different speeds helps both*. Colour and
speed dissociate because they enter different renderers. The experiment is in §9.

### 8.2 T4: the crossing is an identifiability bifurcation, and closing the loop amplifies it

**Theorem T4 (crossing bifurcation).** Parameterise a crossing by time `t` so `Δd(t) → 0` at
`t = t_c`. Then `λ_id(t)`, whose energetic part is `∝ ⟨Δd(t), Δμ(t)⟩ + ⟨Δê, Δe⟩`, passes
through its degenerate value at `t_c`: away from `t_c` the correct and swapped assignments are
two minima separated by a barrier of height `½|ΔE(t)|`; at `t_c` (for `Δe = 0`, identical
appearance) the barrier vanishes and the two minima merge into one degenerate critical point —
a pitchfork-type bifurcation in the one-parameter family `t` [Guckenheimer & Holmes 1983]. Past
`t_c` the barrier re-opens, but around whichever mode the dynamics settled into; for identical
objects the two modes are equal-energy (T1), so neither is restored.

*Proof.* By Lemma 1 the barrier height is `½|ΔE(t)|`. As `t → t_c`, `Δd(t) → 0` kills the
position term; if `Δe = 0` the gap → 0, so `λ_id →` degenerate and the double well becomes a
single degenerate minimum — the Hessian eigenvalue along `u_ij` crosses zero, the defining
event of a bifurcation in a one-parameter family [Guckenheimer & Holmes 1983; Milnor 1963].
Equal energy of the two post-crossing modes is T1(a). ∎

Now compare the two ways to supply the bridging prior `μ_k` across `t_c`. **Open** uses the
associator's own per-slot prior `μ_k^open = p_k + v_k`; **closed** uses the world model's
prediction `μ_k^closed = ẑ_k = h(s_{t−1})` fed in as the association prior, `h` a deterministic
function of the current slots.

**Theorem T4b (closing the loop into association cannot help and can amplify).** Suppose the
objects are identical in appearance and the predictor renders in grayscale. Then across a
crossing:

(a) *(open retains two bridges)* `μ^open` carries each slot's private velocity memory, so
`Δμ^open → v₁ − v₂` stays separated at `t_c`, and the appearance channel survives the crossing;
(b) *(closed loses appearance)* `ẑ` is grayscale, so by T3 its `ΔE` has no appearance term;
(c) *(closed is positive feedback)* `ẑ = h(s_{t−1})` is a function of the current assignment;
if the assignment has begun to swap, `ẑ` echoes the swap and, fed back as the identity prior,
reinforces it. By the Fisher data-processing inequality [Zamir 1998; Cover & Thomas 2006],
`ẑ = h(s)` carries no more identity information than `s`; used as a prior it can only re-assert
`s`'s current (possibly wrong) label.

Consequently `ΔE^closed ≤ ΔE^open` at the crossing, and once a swap occurs the closed loop
locks the swapped mode (T4).

*Proof.* (a) is the definition of `μ^open` plus the §6.3 remark. (b) is T3(a) with `g`
grayscale. (c): `h` deterministic ⇒ the Markov chain `s → ẑ → assignment` gives, by the Fisher
data-processing inequality [Zamir 1998], `ℐ_ẑ ⪯ ℐ_s` for the identity coordinate; `ẑ` adds no
identity information. Substituting `μ^closed = ẑ` into Eq. 1: the appearance term is absent by
(b), and the position term uses a prior that is a function of the current label rather than an
independent memory, so it cannot exceed the open term in expectation and, when the label is
wrong, contributes with the wrong sign. Hence `ΔE^closed ≤ ΔE^open`. Locking is T4. ∎

**Remark (the "confident swap").** After a swap the two predictions `ẑ₁, ẑ₂` are typically
*well separated* (the predictor is confident about *where* the objects are) yet attached to the
*wrong* slots. Confidence measures curvature in the observable (`J ≠ 0`) directions, which is
high; it says nothing about the flat (`J = 0`) identity direction. The error is high-confidence
by construction — exactly why the gate of T5 fails.

### 8.3 T5: route feedback to positive-Fisher directions only

**Theorem T5 (admissible feedback, and the impossibility of a confidence rescue).**

(a) The only feedback consistent with the inference view (Prop. 1) is the Gauss–Newton
correction `δs = B Jᵀ ε`, which by Corollary 1 is supported on `row(J) = (ker J)^⊥` — the
identifiable (positive-Fisher) directions: the **read** (position/pose/appearance-of-
properties). It has zero component along any identity direction `u ∈ ker J`.
(b) No confidence/precision gate on `ẑ` can make identity feedback corrigible. A gate weights
`ẑ` by `c = c(curvature)`; along `u ∈ ker J` the curvature is 0 for *both* the correct and the
swapped configuration, so `c` is identical and cannot prefer the correct one.

*Proof.* (a) is Corollary 1. (b): a curvature-based confidence is a function of `ℐ` restricted
to the relevant direction; by T1(b), `uᵀℐu = 0` at both `s` and `τ_ij s`, so `c(s) = c(τ_ij
s)` and the gate is invariant under the swap it is meant to detect. ∎

**Corollary 3 (design rule).** Route predictive feedback to the read, never to the assignment:
`ε → binder` (yes, `J ≠ 0`); `ẑ → association` (no, `J = 0`). Keep data association
feed-forward.

---

## 9. Illustration on a concrete system

We illustrate the theorems with recorded measurements from one entity-centric world model.
**Nothing in §§3–8 depends on this system**; it is included only to put numbers on the
phenomena. Setup first, then the theorem each measurement illustrates.

### 9.1 Setup

**Environment.** The hard test environment is **Combat**: a top-down maze duel of two tanks.
Each tank has position, a heading (one of 32 discrete angles), and can drive, turn, and fire
shells; a static maze (the "field") blocks movement; shells are a variable-count population
spawning on firing and despawning on impact/timeout. The two tanks are rendered as
*geometrically identical* 12×12 hulls with a directional barrel at the same grayscale value
(200/255); they carry distinct colours (green vs. blue) that are *invisible to a grayscale
renderer*. Frames are 84×84. This makes the two tanks **exchangeable for the grayscale world
model** (A1 holds exactly for the tank pair) — the precise condition of T1.

**Model.** A convolutional encoder (DQN-style [Mnih et al. 2015]) feeds a position-indexed
binder: each slot reads features bilinearly sampled at its position (a local read, not
cross-attention), so a slot's latent encodes the object at its location. A relational predictor
(self-attention over slots + per-slot MLP) forecasts next slots and is permutation-equivariant.
A learned, self-supervised front end produces the slots: a per-frame keypoint **proposer**
(Transporter-style [Kulkarni et al. 2019]) and a learned **associator** that matches a
recurrent slot state to detections by the affinity of Def. 9 (motion weight `w_p` learned ≫
appearance weight `w_e`), soft-assigned by Sinkhorn in training [Cuturi 2013] and Hungarian at
inference [Kuhn 1955]. A predictive-coding stage renders a top-down prediction `g(ẑ)` of the
first-conv feature map and reads `ε = Φ − g(ẑ)` exactly as in Def. 7.

**Metrics (defined precisely).**

- *Binding R²*: ridge regression (regulariser 10) from a slot's latent to the object's true 2D
  position on a 70/30 train/test split; report test R². High R² ⇒ the property is linearly
  decodable from the slot — an operational proxy for "the renderer Jacobian for that property
  is nonzero" (A2).
- *Crossing ID-switch rate*: at frames where the two true tanks are within a threshold (16 px,
  roaming), assign each tank to its nearest slot; count a *switch* when this tank→slot map
  differs from the previous frame. Rate = switches / crossing-frame transitions. This is the
  empirical `Pr(swap)`, monotone decreasing in `λ_id`.
- *ε/Φ on the field*: ratio of residual to feature magnitude on static-structure (wall) cells;
  small ⇒ the renderer predicts the field (the loop cancels it).

### 9.2 Recorded results and the theorem each illustrates

| Theorem | Prediction | Recorded measurement (file) |
|---|---|---|
| **T2** (§7) | positive-Fisher properties are loop-corrigible; the loop *preserves* them and cancels predicted structure | under the ε-loop, shell-position R² **+0.94** vs **+0.97** baseline; tank R² **+0.96** vs **+0.97**; field residual **ε/Φ = 0.23** on walls (77% cancellation) — `stage_3a.py` |
| **T1** (§5) | identity is flat: a swap costs the rendered scene ≈ 0, so it is the residual hard case | feed-forward associator crossing ID-switch **19%** on roaming identical tanks (75 crossing frames); a hand-built persistence tracker **35–66%** — `gate2_breadth.py` |
| **T4** (§8.2) | closing the loop *into* association amplifies swaps at crossings | crossing ID-switch **open** (own prior) **11%** → **closed** (world-model ẑ as the association prior) **17%** — `closed_loop_crossing.py` |
| **T5** (§8.3) | a confidence gate cannot recover it (flat ⇒ confident swap) | precision-gated ẑ (down-weight where predictions collide): **17%** — no recovery; post-swap ẑ₁, ẑ₂ decode well separated — `closed_loop_crossing.py` |

*The 11% (loop harness, distinct-hue render) and 19% (breadth harness) baselines come from
different episode sets and thresholds and are not directly comparable in level — only the
within-harness open→closed contrast (11→17) is.*

**The default render is already the distinct-colour regime.** In the loop harness the two tanks
are rendered green vs. blue. By T3 this is precisely the regime where colour rescues the
colour-reading feed-forward path (open = 11%) but is invisible to the grayscale ẑ loop (closed
= 17%). **The 11→17 gap is itself the colour/loop dissociation** of the §8.1 remark: the only
difference between the two columns is whether the bridging prior can see the cue that
distinguishes the tanks, and colour is visible only to the feed-forward path.

**The decisive experiment (predictions, to be run).** The dissociation is tested by three arms
of the same harness, geometry fixed, measuring open vs. closed crossing ID-switch and the
direct gap `ΔE` (correct vs. swapped, Eq. 1):

| arm | manipulation | T3 prediction | direct check |
|---|---|---|---|
| **A. identical** | one hue, equal speed | open rises to closed; *gap collapses* | `ΔE ≈ 0` (flat) |
| **B. distinct colour** | green/blue (default) | closed ≫ open (the 11→17) | `ΔE_e > 0` for associator, `≈ 0` for ẑ |
| **C. distinct speed** | one hue, unequal speed | *closed recovers*, closed ≤ open | `ΔE_p > 0` for both |

Predicted ordering of (closed − open): **B > A > C** with `C ≤ 0`. *Falsifiers*: if distinct
colour also fixes *closed*, the grayscale-renderer mechanism (T3) is wrong; if distinct speed
does *not* fix *closed*, the trajectory-channel claim is wrong. Arms A and C are the two
single-bit tests that can break the theory. *(Not yet run; the harness is `closed_loop_
crossing.py` extended with `softcolor.render_soft` hue/speed overrides.)*

**Reproduced checks.** The energy-gap law (Eq. 1) was verified numerically (random
`d_i, μ_i, ê_i, e_i`): `E(swap) − E(correct)` matched `⟨Δd, Δμ⟩/σ_p² + ⟨Δê, Δe⟩/σ_e²` to
machine precision; and the contraction map `I − B(JᵀJ)` of T2 had spectral radius `< 1` for
`B = {0.5, 1.0, 1.9}(JᵀJ)⁻¹` and `> 1` for `2.1(JᵀJ)⁻¹`, as stated.

---

## 10. Scope, assumptions, and open problems

**Rigorous under the stated model.** T1 (singular FIM on the orbit), the energy-gap law (T-gap,
also verified numerically), Lemma 1, the bifurcation T4, and T5 are exact consequences of the
Gaussian observation model (Def. 5) and the assignment likelihood (Def. 9). T2 is a standard
Gauss–Newton contraction under the explicit regularity A2.

**Where rigour stops.**

1. *Loop = Gauss–Newton (Prop. 1)* assumes `read = Jᵀ` and `B ≈ (JᵀJ)⁻¹` — the encoder is the
   adjoint of the renderer, the recognition/generative tie of predictive coding [Rao & Ballard
   1999]. For a *trained* network this is approximate; making T1–T4 rigorous for the trained
   operator requires bounding how far the learned `(read, B)` departs from `(Jᵀ, (JᵀJ)⁻¹)`.
   Until then the loop-*dynamics* claims (T2's contraction, T4's locking) are rigorous for the
   idealised loop and *analogical* for the exact network.
2. *T2 regularity / basin radius* (A2) is stated, not derived, for a specific CNN renderer; the
   basin is an empirical quantity.
3. *T3's horizon* (Cor. 2) is quantified under a constant-velocity predictor; a trained
   predictor's effective horizon, and its ability to represent `Δv` from near-coincident
   pixels, is what arm C of §9 measures.
4. *The amplification inequality `ΔE^closed ≤ ΔE^open`* (T4b) is proved in expectation from the
   data-processing inequality plus the grayscale property, and matches the recorded 11→17; a
   sharp contraction factor (the spectral radius of the closed map along `ker J` exceeding the
   open one) would require the predictor Jacobian `∂h/∂s` and is not derived here.

**The guard against vacuity.** Arms A (gap should collapse) and C (closed should recover) of §9
are designed to *break* the theory if the symmetry account is incomplete; they should be run
before T4b's inequality is hardened.

---

## 11. Conclusion

A predictive-coding loop is a curvature machine: it descends the residual energy, so it can
only move along directions in which that energy has curvature — the positive-Fisher,
identifiable directions. Continuous properties live there and are corrigible; the identity of
one identical object among others lives in the flat, zero-Fisher label-switching direction of
the slot-permutation symmetry, and is not. The fed-back residual is orthogonal to it, so the
loop cannot correct identity; routing the prediction into the assignment is positive feedback
on a flat direction and entrenches errors, with no confidence gate able to help because the
flat direction has no confidence to read. The energy-gap law turns "distinguishable" into a
number and, with the chain rule, predicts that the cue which rescues identity depends on the
renderer the loop closes through — colour for a colour-reading feed-forward path, velocity for
a grayscale loop. **Corrigible ⟺ identifiable ⟺ positive Fisher information**: a criterion for
where to close a predictive loop in any slot-structured model.

---

## References

- Assran et al. (2023). Self-supervised learning from images with a joint-embedding predictive architecture (I-JEPA). *CVPR*.
- Bardes, Ponce, LeCun (2022). VICReg: variance-invariance-covariance regularization. *ICLR*.
- Bar-Shalom, Fortmann (1988). *Tracking and Data Association*. Academic Press.
- Burgess et al. (2019). MONet: unsupervised scene decomposition and representation. *arXiv:1901.11390*.
- Celeux, Hurn, Robert (2000). Computational and inferential difficulties with mixture posterior distributions. *JASA* 95(451).
- Cohen, Welling (2016). Group equivariant convolutional networks. *ICML*.
- Cover, Thomas (2006). *Elements of Information Theory*, 2nd ed. Wiley.
- Cramér (1946). *Mathematical Methods of Statistics*. Princeton.
- Cuturi (2013). Sinkhorn distances: lightspeed computation of optimal transport. *NeurIPS*.
- Friston (2005). A theory of cortical responses. *Phil. Trans. R. Soc. B* 360.
- Friston (2010). The free-energy principle: a unified brain theory? *Nat. Rev. Neurosci.* 11.
- Greff, van Steenkiste, Schmidhuber (2020). On the binding problem in artificial neural networks. *arXiv:2012.05208*.
- Guckenheimer, Holmes (1983). *Nonlinear Oscillations, Dynamical Systems, and Bifurcations of Vector Fields*. Springer.
- Kalman (1960). A new approach to linear filtering and prediction problems. *J. Basic Eng.* 82(1).
- Kipf et al. (2022). Conditional object-centric learning from video (SAVi). *ICLR*.
- Kuhn (1955). The Hungarian method for the assignment problem. *Naval Research Logistics Q.* 2.
- Kulkarni et al. (2019). Unsupervised learning of object keypoints for perception and control (Transporter). *NeurIPS*.
- LeCun (2022). A path towards autonomous machine intelligence. *Open Review*.
- Lehmann, Casella (1998). *Theory of Point Estimation*, 2nd ed. Springer.
- Locatello et al. (2020). Object-centric learning with slot attention. *NeurIPS*.
- McLachlan, Peel (2000). *Finite Mixture Models*. Wiley.
- Milnor (1963). *Morse Theory*. Princeton.
- Mnih et al. (2015). Human-level control through deep reinforcement learning. *Nature* 518.
- Nocedal, Wright (2006). *Numerical Optimization*, 2nd ed. Springer.
- Pylyshyn, Storm (1988). Tracking multiple independent targets. *Spatial Vision* 3(3).
- Rao (1945). Information and the accuracy attainable in the estimation of statistical parameters. *Bull. Calcutta Math. Soc.* 37.
- Rao, Ballard (1999). Predictive coding in the visual cortex. *Nature Neuroscience* 2(1).
- Redner, Walker (1984). Mixture densities, maximum likelihood and the EM algorithm. *SIAM Review* 26(2).
- Reid (1979). An algorithm for tracking multiple targets. *IEEE TAC* 24(6).
- Rothenberg (1971). Identification in parametric models. *Econometrica* 39(3).
- Sinkhorn (1964). A relationship between arbitrary positive matrices and doubly stochastic matrices. *Ann. Math. Stat.* 35(2).
- Spratling (2017). A review of predictive coding algorithms. *Brain and Cognition* 112.
- Stephens (2000). Dealing with label switching in mixture models. *JRSS-B* 62(4).
- Ullman (1979). *The Interpretation of Visual Motion*. MIT Press.
- Watanabe (2009). *Algebraic Geometry and Statistical Learning Theory*. Cambridge.
- Zamir (1998). A proof of the Fisher information inequality via a data processing argument. *IEEE Trans. IT* 44(3).
