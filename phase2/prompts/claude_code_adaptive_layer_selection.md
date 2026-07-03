# Claude Code — Adaptive vision (rung 1): per-slot dynamic layer selection from observed geometry

## Why (the generalization fix, not another patch)
The binder currently reads fixed layers ($\varphi^1$ RF 8 + $\varphi^3$ RF 36), chosen against
Breakout's $\sim$37px entity spacing. That is a static, scale-tuned choice and it does NOT generalize
(Combat's 5px tanks already break it; fewer-K just relocates the static choice to a fixed $K$). The
\emph{principle} generalizes, the \emph{layer} does not. So: make the read layer a per-slot function of
the entity geometry the front-end \emph{observes}, with no fixed layer, no fixed $K$, no per-game
constants. This is rung 1 of the adaptive-vision component (foveation); the crop-and-zoom beyond the
encoder's resolution floor is a later rung (see Scope).

## The mechanism (per slot, driven by observed geometry)
The encoder gives layers with known geometry (from the actual stack):

| layer | grid | jump $j_\ell$ | $\mathrm{RF}_\ell$ |
|---|---|---|---|
| $\varphi^1$ | $20\times20$ | 4px | **8px** |
| $\varphi^2$ | $9\times9$ | 8px | **20px** |
| $\varphi^3$ | $7\times7$ | 8px | **36px** |

For slot $k$ at seed position $\vp_k$, estimate two quantities from the seed/keypoints (eval uses true
state only for scoring):
- **local spacing** $\Delta_k$ = distance from $\vp_k$ to the nearest other keypoint (nearest-neighbour).
- **entity extent** $s_k$ = spatial spread of the Transporter softmax heatmap at slot $k$ (sharp peak
  $\Rightarrow$ small entity; diffuse $\Rightarrow$ large). Game-agnostic — a property of the detector.

Then select, per slot:
\[
\ell_{\text{sep}}(k)=\max\{\ell:\ \mathrm{RF}_\ell < \alpha\,\Delta_k\}\quad(\text{deepest \emph{separable}, }\alpha\!\approx\!0.5),
\qquad
\ell_{\text{content}}(k)=\arg\min_\ell |\mathrm{RF}_\ell - s_k|.
\]
The slot reads $\vz_k=g\big(\mathcal{B}(\Phi^{\ell_{\text{sep}}(k)},\vp_k)\Vert \mathcal{B}(\Phi^{\ell_{\text{content}}(k)},\vp_k)\Vert\gamma(\vp_k)\big)$.
If \textbf{no} layer satisfies $\mathrm{RF}_\ell<\alpha\Delta_k$ (entities too dense/small for even
$\varphi^1$), \textbf{flag the resolution floor} (do not silently fall back) — that is the signal the
foveal crop-zoom rung is required, and it is out of scope here.

This rung has **two stages**. **Stage A** is the \emph{rule-based} selection above — a deterministic
function of geometry, \emph{not trained} — which validates the principle cheaply. **Stage B**, built
\emph{only if A passes its gates}, is a \emph{differentiable, trainable} version that learns the
selection end-to-end. Do not build B on an unvalidated principle.

## Stage A gates (rule-based selection — a non-trained probe, cheap)
1. **Breakout no-regression (recovers the hand-tuned choice).** On Breakout, $\Delta_k\!\approx\!37$,
   $s_k$ small $\Rightarrow$ the rule must pick $\varphi^1$(sep)$+\varphi^3$(content) and match the
   fixed-layer baseline (decorrelated binding diagonal $\approx0.97/0.12$). \emph{Proving it re-derives
   the hand choice when the geometry warrants is the whole point.}
2. **Adapts where fixed fails (the generalization test).** On a SCALE-VARYING game (below), the
   adaptive read binds entities \emph{across scales} where the fixed $\varphi^1/\varphi^3$ fails on the
   off-scale entity. Report per-entity decorrelated separation gap (Eq.~``$\mathrm{gap}$''), adaptive
   vs fixed.
3. **Resolution-floor honesty.** Construct a case with entities too small/dense for $\varphi^1$
   ($\Delta<\alpha^{-1}\cdot 8$px) and confirm it \emph{flags} rather than silently mis-binds.

\medskip\noindent\textbf{If Stage A clears gates 1--2 (and 3 flags correctly) $\Rightarrow$ build Stage B. Otherwise stop and report.}

## Stage B — differentiable, trainable selection (only if Stage A passes)
Replace the hard $\arg\max/\max$ with a per-slot \textbf{soft scale-attention} over the layers, so the
selection is learned end-to-end through the binding/prediction loss:
\[
w_\ell(k)=\mathrm{softmax}_\ell\big(\psi_\eta([\,\mathrm{RF}_\ell,\ \Delta_k,\ s_k\,])\big),\qquad
\vz_k = g\Big(\textstyle\sum_\ell w_\ell(k)\,\mathcal{B}(\Phi^\ell,\vp_k)\ \Vert\ \gamma(\vp_k)\Big),
\]
where $\psi_\eta$ is a small MLP. Requirements:
- **Initialize $\psi_\eta$ to reproduce the Stage-A hard rule** (warm-start from the validated
  heuristic; logits $\propto -|\mathrm{RF}_\ell-\text{target}|$), then train. It starts validated and
  \emph{refines} (e.g.\ blends layers on ambiguous/intermediate scales the hard rule rounds off).
- **Train on the SCALE-VARYING data**, so adaptation is \emph{necessary} (single-scale data lets it
  collapse to a fixed layer — the recurring ``unused unless forced'' failure). The Gumbel-softmax
  variant is acceptable if you want near-hard selection with gradients.
- The MLP $\psi_\eta$ conditions \emph{only} on $(\mathrm{RF}_\ell,\Delta_k,s_k)$ — no per-game
  constants, no slot identity.

### Stage B gates
1. **Matches the rule where it's clear:** on Breakout the learned $w_\ell(k)$ concentrate on
   $\varphi^1/\varphi^3$ and binding $\ge$ Stage A / the fixed baseline (no regression).
2. **Does not collapse — stays geometry-responsive:** the selected/weighted scale must \emph{vary with}
   $\Delta_k,s_k$ (report $\mathrm{corr}(\text{eff.\ scale},\,s_k)$ and the per-layer weight entropy); a
   weight that ignores geometry and pins one layer is a FAIL (it has degenerated to a fixed read).
3. **Matches or beats Stage A on the scale-varying test** (per-entity separation gap), \emph{and}
   trains stably end-to-end with the binder/predictor.

## The test game (scale-isolating — NOT Combat)
Do NOT develop this on Combat — Combat confounds scale with identity-swap (two identical sprites) and
rotation. Use a clean scale-isolating setup, cheapest first:
- **Cheapest:** take an existing sim (Breakout or Pong) and \textbf{resize one entity} (e.g. a large
  paddle $\sim$24px and a small ball $\sim$3px, or a 2nd entity at a very different size), distinct
  identities, no rotation/maze. The fixed $\varphi^1/\varphi^3$ (tuned to the original scale) should
  mis-bind the off-scale entity; the adaptive read should bind both.
- Optionally a minimal multi-scale sim: $\ge2$ moving entities of clearly different extents.

## Do NOT
- No fixed layer, no fixed $K$, no per-game constants — the per-slot layer is a function of observed
  $\Delta_k,s_k$ only.
- Do NOT develop/validate on Combat (confounded). Scale-isolating game only.
- Do NOT silently fall back when no layer separates — flag the resolution floor.
- This is the binding READ only — do not touch the predictor, recipe, or seed-selection algorithm.
- Geometry is \emph{observed} (from keypoints/heatmap); true state is eval-only, for scoring.

## Scope (what this rung is and isn't)
This is adaptive scale-\emph{selection among the existing encoder layers} — the discrete-layer,
``read at the entity's scale'' step. It handles entities whose scale falls \emph{within} the encoder's
layer range. It does NOT add resolution beyond the encoder (the 84$\times$84 / $\varphi^1$ floor):
when entities are smaller/denser than $\varphi^1$ resolves, gate 3 flags it and the fix is the foveal
\emph{crop-and-zoom} (peripheral gist + high-res foveal glimpse + saccadic selection) — the next rung,
and the answer to the ``thousands of elements'' regime.

## Persist
`results/adaptive_layer.npz`:
- \emph{Stage A:} per-slot $\Delta_k,s_k$, selected $\ell_{\text{sep}},\ell_{\text{content}}$,
  decorrelated separation gap per entity (adaptive vs fixed) on Breakout and the scale-varying test,
  the resolution-floor flag cases.
- \emph{Stage B (if built):} the learned per-layer weights $w_\ell(k)$ vs $(\Delta_k,s_k)$, the
  effective-scale$\leftrightarrow s_k$ correlation and weight entropy (collapse check), separation gap
  vs Stage A, and the warm-start-vs-trained comparison. Save $\psi_\eta$.

## Transferable result this rung banks
The binder's read scale is no longer a constant tuned to one game: it is selected per slot from the
entity geometry the front-end observes, re-deriving the hand-tuned $\varphi^1/\varphi^3$ on Breakout
and binding across scales where the fixed choice fails — with an explicit resolution-floor flag that
names when the deeper foveal rung is required.
