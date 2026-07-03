# Claude Code — Stage A (revised): adaptive layer selection, ISOLATED from detection + decode

## What Stage A v1 found (and why this revision)
v1 surfaced three issues — only one was the rule; the other two were the GATE failing to isolate it:
1. **Rule logic bug:** $\ell_{\text{content}}$ was specified as *extent-matched* ($\arg\min|\mathrm{RF}-s|$),
   and $s$ = Transporter heatmap spread does NOT measure entity extent (the detector localizes a sharp
   point, so the 32px paddle reads $s\!\approx\!2$px like the 2px ball). Banked finding. **Fix:**
   reformulate $\ell_{\text{content}}$ as the *deepest separable* layer (spacing-driven), below.
2. **Detection leaked into the gate:** geometry came from Transporter keypoints; small-entity
   under-keying gave a $\Delta\!=\!7$px artifact $\Rightarrow$ a spurious floor flag (not real density).
   **Fix:** gate on KNOWN / direct-render geometry — isolate the rule from the detector.
3. **Confounded decode metric:** off-diagonal $R^2$ was inflated by the constant-$y$ paddle
   (low-variance-target freebie). **Fix:** gate with the confound-free ABLATION-STRADDLE metric from
   the core probe, not a decode.

The validated RF-vs-spacing principle (the straddle probe) is untouched; this is a reformulation +
gate-isolation, not a new component.

## The rule (revised — both reads spacing-driven; no extent signal as a selector)
Per slot $k$, with local spacing $\Delta_k$ (nearest-neighbour keypoint distance) and a crude extent
$s_k$ (see below):
\[
\ell_{\text{local}} = \text{shallowest layer }(\varphi^1)\ \ \text{(finest localization; general, not game-tuned)},
\qquad
\ell_{\text{content}}(k)=\max\{\ell:\ \mathrm{RF}_\ell + s_k < \Delta_k\}\ \ \text{(deepest \emph{separable})}.
\]
Read $\vz_k=g\big(\mathcal{B}(\Phi^{\ell_{\text{local}}},\vp_k)\Vert \mathcal{B}(\Phi^{\ell_{\text{content}}(k)},\vp_k)\Vert\gamma(\vp_k)\big)$.
$\ell_{\text{content}}$ goes as deep as possible *while still separating* — that is why Breakout reads
$\varphi^3$ (it just clears at $\Delta\!=\!38.7$); at tighter spacing it falls back toward $\varphi^1$.
**Floor flag:** if even $\varphi^1$ fails ($\mathrm{RF}_{\varphi^1}+s_k \ge \Delta_k$) $\Rightarrow$ no
separable layer $\Rightarrow$ flag (foveal-rung signal).

**$s_k$ is demoted to a threshold correction only**, not the content selector. Do NOT use heatmap
spread (it's flat — the v1 finding). Use a crude observed extent — the spatial spread of pixel/conv
\emph{intensity} in a window around the keypoint, which actually scales with the entity. Precision
doesn't matter: it only nudges the $\mathrm{RF}_\ell + s_k < \Delta_k$ boundary; a margin would do.

## Isolate the gate (the v1 lesson): known geometry + straddle metric
- **Geometry:** supply $\Delta_k, s_k$ from KNOWN / direct-render positions (eval-only), NOT Transporter
  keypoints. This gate tests the *layer rule*, not the detector. (Small-entity under-keying is a
  separate perception problem, tested elsewhere — keep it out of here.)
- **Metric:** score binding with the ABLATION-STRADDLE (render with-both vs each-solo; relative patch
  change when the neighbour is added), the confound-free measure from `adaptive_layer.py`. Do NOT use
  decode off-diagonal $R^2$ (the constant-$y$ confound).

## Stage A gates (each isolates the rule)
1. **SELECTION (re-derives the hand choice).** On Breakout ($\Delta\!\approx\!38.7$, clean bg), the rule
   must SELECT $\varphi^1$(local) $+ \varphi^3$(content). If it picks the hand layers, the binding is
   identical to the fixed baseline *by construction* — so gate 1 is a selection check, no decode needed.
2. **ADAPTS (the generalization point).** On a scale-varying layout with KNOWN geometry, the adaptive
   read's straddle stays low for *both* an off-scale large entity and a small one, where the FIXED
   $\varphi^1/\varphi^3$ straddles on the entity whose $\mathrm{RF}_{\varphi^3}+s$ exceeds $\Delta$.
   Report adaptive-vs-fixed straddle per entity.
3. **FLOOR (honest, detection-free).** Construct a genuinely dense case (true $\Delta < \mathrm{RF}_{\varphi^1}+s$,
   KNOWN geometry) and confirm it flags — distinct from v1's spurious flag, which was a keypoint artifact.

## Do NOT
- $\ell_{\text{content}}$ is deepest-separable (spacing-driven), NOT extent-matched; $s_k$ only in the
  threshold, crude, from intensity footprint (never heatmap spread).
- No decode off-diagonal in the gate (confounded). Straddle only.
- No Transporter geometry in the gate (conflates with detection). Known/direct-render only.
- No per-game constants: $\ell_{\text{local}}$ = shallowest (general), $\ell_{\text{content}}$ from
  observed $\Delta_k$.

## Stage B (only if A passes) — differentiable, trainable
Unchanged from the prior spec (per-slot soft scale-attention $w_\ell(k)=\mathrm{softmax}(\psi_\eta([\mathrm{RF}_\ell,\Delta_k,s_k]))$,
trained end-to-end on scale-varying data, gated on staying geometry-responsive / not collapsing) —
but **warm-start $\psi_\eta$ to the *corrected* rule** ($\ell_{\text{local}}$ + deepest-separable
$\ell_{\text{content}}$), not the extent-matched v1 target.

## Persist
`results/adaptive_layer_stageA.npz`: per-entity $\Delta_k, s_k$, selected $\ell_{\text{local}},\ell_{\text{content}}$,
adaptive-vs-fixed straddle on Breakout (selection) and the scale-varying layout (adapts), and the
floor-case flag — all on KNOWN geometry, straddle metric.

## Transferable result
The binder's content read is the *deepest separable* layer chosen from observed spacing (no extent
selector, which the v1 heatmap finding ruled out); it re-derives the hand-tuned $\varphi^1/\varphi^3$
on Breakout and stays separable across scales where the fixed choice entangles — measured with the
confound-free straddle metric on isolated geometry, so a pass is attributable to the rule alone.
