# Claude Code — Adaptive layer: the threshold fix, then Stage B (trainable)

## Part 1 — Fix the separability threshold (drop s_self; calibrate from the straddle probe)
Stage A passed, with one rough edge: the threshold used $\mathrm{RF}_\ell + s_{\text{self}} < \Delta$,
which is wrong in two ways the gate exposed.
- **$s_{\text{self}}$ does not belong** — reading an entity's own body is *content*, not straddle. It's
  why the wide paddle over-stepped to $\varphi^2$ (its 32px footprint inflated the threshold) even
  though fixed-$\varphi^3$ measured $0.00$ (clean). Drop it.
- **The contaminant is the NEIGHBOUR** — at $\Delta=25$ the small entity picked $\varphi^2$ and
  straddled $0.78$ because the rule ignored the 20px big neighbour reaching into the read.

But a scalar $\mathrm{RF}_\ell + s_{\text{neighbour}}$ is still only approximate: entities are
anisotropic (the wide-but-thin paddle doesn't contaminate the ball's $\varphi^3$ at 38.7px despite its
32px width — what matters is its extent *toward* the ball). So **do not hand-tune a scalar formula.**

**Fix:** calibrate the separability decision from the straddle probe you already have.
1. Run the ablation-straddle probe over a grid of (spacing $\Delta$ $\times$ neighbour extent $s_B$),
   per layer — it already measures the true boundary, confound-free.
2. Fit a simple calibrated test $\mathrm{separable}(\ell,\Delta,s_B)=[\,\widehat{\mathrm{straddle}}(\ell;\Delta,s_B)<\tau\,]$
   (small $\tau$, e.g.\ 0.1) — e.g.\ an effective per-layer threshold $\Delta > T_\ell(s_B)$ read off
   the boundary. No $s_{\text{self}}$ term; $s_B$ = the nearest neighbour's observed extent.
3. The rule becomes $\ell_{\text{local}}=\varphi^1$ (shallowest, unchanged),
   $\ell_{\text{content}}(k)=$ deepest $\ell$ with $\mathrm{separable}(\ell,\Delta_k,s_{B(k)})$; floor
   flag if even $\varphi^1$ is not separable.

**Re-confirm (known geometry + straddle metric, as before):**
- Gate 1: the paddle now selects $\varphi^3$ (matching the hand layer and its measured $0.00$); ball $\varphi^3$. Clean re-derivation.
- Gate 2: $\Delta=25$ small no longer picks a straddling layer — it either floors or picks a separable one (no $0.78$); the adapts-where-fixed-fails cells (e.g.\ $\Delta=35$) still hold.
- Gate 3: genuine density still flags; non-dense does not.

Only after these re-confirm do Part 2.

## Part 2 — Stage B: differentiable, trainable scale selection
Replace the hard deepest-separable pick with a per-slot **soft scale-attention** over the layers,
learned end-to-end through the binding/prediction loss:
\[
w_\ell(k)=\mathrm{softmax}_\ell\big(\psi_\eta([\,\mathrm{RF}_\ell,\ \Delta_k,\ s_{B(k)}\,])\big),\qquad
\vz_k=g\Big(\mathcal{B}(\Phi^{\varphi^1},\vp_k)\ \Vert\ \textstyle\sum_\ell w_\ell(k)\,\mathcal{B}(\Phi^\ell,\vp_k)\ \Vert\ \gamma(\vp_k)\Big),
\]
i.e.\ a fixed shallow local read $+$ a soft-attention content read. $\psi_\eta$ is a small MLP
conditioned ONLY on $(\mathrm{RF}_\ell,\Delta_k,s_{B(k)})$ — neighbour extent, not self; no per-game
constants, no slot identity.

Requirements:
- **Warm-start $\psi_\eta$ to the *corrected* Part-1 rule** (deepest-separable from the calibrated
  threshold) — start validated, then refine (e.g.\ blend layers on intermediate spacings the hard rule
  rounds off). Gumbel-softmax is acceptable if you want near-hard selection with gradients.
- **Train on the SCALE-VARYING data**, so adaptation is *necessary* — single-scale data lets it
  collapse to a fixed layer (the recurring "unused unless forced" failure).

### Stage B gates
1. **Matches the rule where it's clear:** on Breakout the weights concentrate on $\varphi^3$ (content)
   and binding $\ge$ Stage A / fixed baseline (no regression), on the straddle metric.
2. **Stays geometry-responsive — does not collapse:** the weighted/effective content scale must *vary
   with* $\Delta_k$ and $s_{B(k)}$. Report $\mathrm{corr}(\text{eff.\ scale},\Delta_k)$ and the per-layer
   weight entropy; a selector that ignores geometry and pins one layer is a FAIL (degenerate to fixed).
3. **Matches or beats Stage A on the scale-varying test** (per-entity straddle), and trains stably with
   the binder/predictor.

## Do NOT
- No $s_{\text{self}}$ in the separability threshold (it's content, not straddle).
- No hand-tuned scalar extent formula — calibrate the boundary from the straddle probe.
- No decode off-diagonal anywhere (confounded); straddle metric only, on known geometry for the gates.
- Stage B $\psi_\eta$ conditions on $(\mathrm{RF}_\ell,\Delta_k,s_{B})$ only; no per-game constants.
- Build Stage B only after Part 1 re-confirms gates 1–3.

## Persist
`results/adaptive_layer_fix.npz`: the calibrated $T_\ell(s_B)$ boundary, re-confirmed gate 1/2/3 with
selected layers and straddle (adaptive vs fixed). `results/adaptive_layer_stageB.npz`: learned
$w_\ell(k)$ vs $(\Delta_k,s_B)$, eff.-scale$\leftrightarrow\Delta$ correlation + weight entropy (collapse
check), straddle vs Stage A, warm-start-vs-trained comparison; save $\psi_\eta$.

## Transferable result
The binder's content read is the deepest *separable* layer, with separability **calibrated from a
confound-free ablation** (not a hand-tuned scalar) and driven by observed spacing and neighbour extent —
then made a trained, geometry-conditioned soft attention that refines the rule without collapsing to a
fixed layer. Re-derives $\varphi^1/\varphi^3$ on Breakout, adapts across scales, flags the resolution
floor honestly.
