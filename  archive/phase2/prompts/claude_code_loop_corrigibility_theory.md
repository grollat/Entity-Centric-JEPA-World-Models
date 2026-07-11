# Research line — A theory of loop-corrigibility: why predictive feedback fixes properties but not identity

## The claim to prove (the empirical result, made into a theorem)
In a predictive-coding loop where the world model's prediction feeds back into perception, **continuous
per-entity properties (position, pose, appearance) are corrigible — the loop drives their error to zero — but
the slot↔entity identity assignment among *exchangeable* (identical) entities is NOT corrigible — a wrong
assignment is a fixed point the loop cannot leave, and feedback can only entrench it.** Empirically: feeding
`ẑ` into association amplified crossing ID-switch 11→17%; a confidence gate couldn't rescue it because an
identical-object swap is a *confident* error.

The conjecture is that this asymmetry is not a tuning accident but a **structural identifiability result**, and
that one quantity governs it: the **Fisher information** of the predictive observation about the degree of
freedom. The program below is to prove it, state the exact conditions, and validate the theory against the
phase-0 measurements.

## The one-line idea
**Corrigible ⟺ identifiable ⟺ the predictive objective has positive curvature in that direction.**
Position moves the rendered image → positive Fisher information → corrigible. Relabeling two identical entities
leaves the rendered image invariant → the objective is *symmetric* → zero Fisher information along the
relabeling orbit (singular FIM) → non-identifiable → non-corrigible. Identity-among-identicals is the **label-
switching symmetry** of a mixture/slot likelihood; the loop is a gradient flow that cannot cross between the
symmetric modes.

## Formalization (objects to define precisely)
- **Generative renderer** `g`: slot configuration → predicted feature map. Slot config splits into
  **continuous states** `θ = (p_k, pose_k, app_k)_k` and a **discrete assignment** `π ∈ S_N` (which slot owns
  which entity).
- **Residual energy / loss** `L(θ, π) = ‖Φ − g(θ, π)‖²` (the loop's objective; `Φ` = observed feature map).
- **The loop** as dynamics: `(θ, π)_{t+1} = (θ,π)_t − η ∇ L` (gradient-like; formalize the actual ε-feedback
  update — binder-read + predictor-carry — as approximate gradient descent / a fixed-point map on `L`, and
  state the approximation).
- **Exchangeability:** entities `i, j` are *identical* iff swapping their generative parameters leaves `g`
  invariant: `g(θ, τ_{ij}∘π) = g(θ, π)` for the transposition `τ_{ij}` (with matched `θ`). This is the
  hypothesis class where the result bites.

## Target theorems
**T1 (identity non-corrigibility = label-switching symmetry).** If entities `i,j` are exchangeable, then `L` is
invariant under the relabeling `τ_{ij}`. Hence (a) any assignment is a critical point along the permutation
orbit, (b) the Fisher information matrix `I(π)` is singular along that orbit (zero curvature), and (c) the
swapped configuration has *identical* loss and is a stable fixed point of the loop — no gradient restores the
correct labels. ⇒ identity is non-corrigible. *(Standard symmetry + identifiability; the work is stating it for
the slot/renderer setting and the specific ε-loop update.)*

**T2 (property corrigibility = positive Fisher information).** If `g` is locally injective in a continuous
state `θ_k` (moving a slot changes the rendered features — a localized renderer), then `∂²L/∂θ_k²` is positive
definite near the truth ⇒ the loop is a local contraction toward `θ_k*` with rate set by the Fisher
eigenvalues. ⇒ position/pose/appearance are corrigible, with a quantifiable rate and basin of attraction.

**T3 (the exact symmetry-breaking condition — when identity *becomes* corrigible).** The `τ_{ij}` symmetry of
`L` is broken, and identity becomes corrigible, iff the two entities are distinguishable in the data the loss
sees — by **appearance** (`app_i ≠ app_j`) OR by **trajectory within the prediction horizon**
(their predicted future positions differ, so the *temporal* likelihood is not `τ_{ij}`-invariant). This is the
precise statement of "spatiotemporal continuity primary, appearance secondary": motion breaks the symmetry via
trajectory; identical static objects can only be broken by appearance.

**T4 (crossing = identifiability bifurcation — why crossings specifically cause swaps).** Away from a crossing,
distinct trajectories break the symmetry → the identity-related Fisher eigenvalue is positive (identity locally
identifiable/corrigible). **At a crossing the trajectories momentarily coincide → the symmetry is restored →
that eigenvalue passes through zero** → a swap can occur at zero cost. Post-crossing the symmetry re-breaks but
now locks the *swapped* mode (the loop's feedback entrenches it). This is a precise, testable account of the
crossing wall and of why the loop *amplifies* it (the entrenchment in T1 acts exactly at the post-crossing
re-breaking).

**T5 (prescriptive corollary).** Therefore feedback should be routed only to positive-Fisher (corrigible)
degrees of freedom — the read — and never to the symmetry-orbit (identity). `ε → binder` ✓; `ẑ → association` ✗.
A confidence/precision gate cannot recover the loop into identity because along a symmetry direction the
likelihood (hence any confidence derived from it) is *flat* — the swap is high-confidence by construction.

## Proof strategy / tools (don't reinvent — cite and adapt)
- **Identifiability & Fisher information:** non-identifiable parameters = singular FIM = flat likelihood
  directions; estimable directions have positive Fisher info (Cramér–Rao). This is the spine of T1/T2.
- **Label-switching / permutation symmetry of mixture likelihoods** (Bayesian mixture & clustering literature):
  the likelihood's `S_N` symmetry, the `N!` symmetric posterior modes, and why local inference/EM cannot cross
  them — this *is* T1 in a sister setting; adapt it to the slot renderer.
- **Observability** (control-theoretic): identity-through-time as an observability question on the
  slots-as-state system; T3/T4 are observability gained/lost as trajectories separate/coincide.
- **Linear stability / Morse theory of the loop:** linearize the loop map at the true config; Hessian = (for
  the right loss) the Fisher information; positive eigenvalues → contraction (corrigible), zero eigenvalues
  (symmetry) → neutral/entrench; eigenvalue crossing zero at a coincidence → bifurcation (T4).
- **Data-processing / no-information arguments:** a deterministic feedback map cannot create Fisher information
  the observation doesn't contain — formalizes "the loop can't fix what the data can't identify."

## Empirical validation (the theory must match phase-0 — these are the checks)
- **T2:** measure the position-correction contraction rate under the live ε-loop; compare to the Fisher/Hessian
  eigenvalue prediction.
- **T1/T5:** confirm the identity-swap loss-gap is ≈0 for identical entities (flat direction) and that
  confidence is uninformative there (the measured "confident swap").
- **T3:** show identity becomes corrigible when entities are made *distinguishable* — give the Combat tanks
  distinct soft colours (the M1 test bed!) or distinct speeds, and verify crossing ID-switch drops and that
  `ẑ`-into-association *stops* hurting (symmetry broken ⇒ feedback now helps). **This is the decisive,
  cheap experiment** — it turns the theorem into a knob.
- **T4:** track the identity-related Fisher eigenvalue (or a proxy: trajectory separation) through a crossing
  and show swaps occur exactly where it dips to zero.

## Why this is worth a theory line (scope + honesty)
- It converts a banked engineering decision ("don't close the loop into identity") into a **general,
  conditioned law** with a knob (T3) and a mechanism (T4) — the kind of result that transfers beyond games and
  beyond this architecture (any entity-centric model with a predictive loop).
- **Honest status:** this is a *conjecture with a strong proof strategy*, not a finished theorem. The real work
  is (i) formalizing the ε-loop update as gradient/fixed-point dynamics on `L` (the approximation that makes
  T1–T4 rigorous), (ii) the exact regularity conditions on `g` for T2, (iii) making T3's "within the prediction
  horizon" quantitative. The empirical checks (esp. T3's distinguishability knob) guard against a vacuous or
  over-strong statement.
- **Falsification:** if making entities distinguishable does NOT restore identity-corrigibility (T3 fails), the
  symmetry story is incomplete and the result is narrower than claimed — run that experiment early.

## Deliverable
`phase2/theory/loop_corrigibility.{tex,md}`: definitions, T1–T5 with proofs (or proof sketches + the precise
open conditions), the four empirical validations against phase-0 numbers, and a paper-section draft
("Where predictive coding helps and hurts in entity-centric models: a corrigibility/identifiability law").
Cross-link the design doc's "loop scope" note. This is a *theory* deliverable — no model changes; it explains
and bounds the architecture already built.

## One line
Prove that the predictive loop can only correct degrees of freedom the observation carries Fisher information
about; identity among identical entities is a symmetry (zero Fisher, label-switching) so it is structurally
non-corrigible — corrigible-read / incorrigible-identity is identifiability, and the symmetry breaks (identity
becomes fixable) exactly when appearance or trajectory distinguishes the entities.
