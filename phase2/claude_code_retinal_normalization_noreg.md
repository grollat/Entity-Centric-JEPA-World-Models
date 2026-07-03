# Claude Code — Retinal normalization front-end + no-regression on the closed games

## Why
Add a retinal-style gain-control layer at the input — the canonical early-vision computation: center-
surround (local mean subtraction / lateral inhibition) + divisive normalization (divide by local energy
with a semi-saturation constant). Purpose is NOT to fix Combat (it won't — those blockers are
localization/SNR). It's a **transfer + de-scaffolding** layer: it makes downstream mechanisms see a
palette/contrast-invariant signal so they port across games (and eventually to variable real-world
illumination), and it **strips the absolute-value scaffold** (a seed can no longer lean on "ball=255,
paddle=200"; it must use contrast/structure/motion — the more general signal). This run *adds* it and
*proves it doesn't regress the closed games* before it's carried into the transfer eval.

## The layer (fixed, not learned — fewest knobs for the first test)
Per frame, upstream of EVERYTHING (encoder, Transporter, and the C0 motion / C1 structural channels all
read the normalized signal — this is where the retina sits, before the magno/parvo split):
1. (optional) global luminance gain: divide by the frame-mean (near-noop on fixed-illumination Atari;
   keep minimal).
2. **center-surround:** `cs = x − blur_a(x)` (local-mean subtraction; surround radius `a` a hyperparam).
3. **divisive normalization:** `out = cs / sqrt(σ² + blur_b(cs²))` — local energy in the denominator,
   `σ` = semi-saturation constant (REQUIRED — without it, near-empty frames amplify noise).
Fixed kernels; expose `a, b, σ` as the only hyperparameters. (Learned/adaptive version is later, not now.)

## How to test it fairly — the encoder is per-game, so RETRAIN BOTH GAMES
Clarification on what's "frozen": the conv encoder is trained on each game's RAW pixels, then frozen
*mid-recipe* (`_load_frozen`) only so conditioning modules stack on top — it is NOT one encoder frozen
across games (Pong retrained its own weights). So adding normalization is not threading a new
distribution through a fixed encoder: you simply **retrain each game's full stack (encoder + binder +
predictor) on the normalized input**, and the encoder learns the normalized statistics directly. That is
the real no-reg, and it removes any distribution-shift confound.
- **Primary — retrained no-reg (both closed games):** retrain **Breakout and Pong end-to-end** on
  normalized input (recipe weights + architecture shape unchanged), re-run all gates, compare to baseline.
- **Optional — drop-in brittleness probe (cheap):** insert the layer in front of an *already-trained*
  model WITHOUT retraining, re-run the gates. A drop here is NOT a verdict on normalization — it just
  measures how palette-dependent the current weights are (a transfer-readiness diagnostic). Skip if not
  informative.

## No-regression gates (closed games — must match baseline within tolerance, retrained on normalized input)
- **Breakout:** binding (ball/paddle decorrelated separation), dynamics beats CV (the 7/8 geometries),
  the recipe (brick-coupling one-step + the english surface). Match the paper baselines.
- **Pong:** G-seed (effector 100%, per-entity localization paddle/ball/opponent), G-bind separation gate
  (ball/paddle/opponent gaps positive), G-pred beats CV (paddle 3×, opponent modeled), G-field inert.
- Report every gate before/after, per-entity distributions, decorrelated separation as standard.
- **Combat (sanity only, not a no-reg):** confirm the C0 motion / C1 structural channels still produce
  sensible localization on normalized input (the Stage-0 0.38× mover result shouldn't break); Combat
  isn't expected to pass anything here.

## De-scaffolding check (the bonus the layer is supposed to deliver)
Report whether any seed/gate was relying on **absolute pixel value**. Normalization removes that cue; if
a gate only passed via absolute value and now must re-derive via contrast/structure, surface it — that's
a scaffold exposed (desirable), not a failure. Note which gates are value-dependent vs contrast-robust.

## Decision (pre-registered)
- **Mode B gates within tolerance of baseline** ⇒ retinal normalization is a viable, near-neutral front-
  end on fixed-illumination games → carry it into the transfer/efficiency eval, where palette/contrast
  invariance is supposed to pay off. Tune `a,b,σ` only as needed to hit neutrality.
- **Gates regress in B** ⇒ localize the cause: frozen-encoder feature degradation (then the encoder is
  input-statistics-brittle — re-sourcing flagged, not done) vs normalization destroying needed signal
  (wrong `σ`/surround). Name it; do not carry a regressing front-end forward.

## Do NOT
- Don't expect/claim this fixes Combat — it's a transfer/robustness + de-scaffolding layer.
- Fixed normalization only this run (no learned/adaptive version yet); `σ` floor mandatory.
- Retrain each game's FULL stack (encoder + binder + predictor) on normalized input — the encoder is
  per-game, so there is no frozen-source issue. Recipe weights and architecture shape unchanged.
- Per-gate / per-entity distributions + decorrelated separation, never pooled means.
- No game-specific constants in the layer; identical `a,b,σ` across games (the Space-Invaders-unchanged
  test for the ledger).

## Persist
`results/retinal_norm_noreg.npz`: per-gate before/after for Breakout + Pong (retrained on normalized
input; optional drop-in probe), the value-dependent-vs-contrast-robust tag per gate, Combat C0/C1 sanity,
chosen `a,b,σ`.
Update `SEED_ROBUSTNESS_REPORT.md` (front-end section), `LEDGER.md` (retinal-normalization row with the
transfer justification + Space-Invaders-unchanged test), and the paper's front-end note if it passes.

## Transferable result
A fixed retinal-style normalization front-end (center-surround + divisive normalization with semi-
saturation), upstream of the magno/parvo channels, shown **near-neutral on the fixed-illumination closed
games** (Mode B gates hold) — or a clean localization of what it costs and why (frozen-encoder brittleness
vs lost signal). Either way it's positioned for the transfer eval, where palette/contrast invariance is
the actual payoff, and it removes the absolute-value scaffold so the seed must use contrast/structure/
motion. The Mode-A drop-in number is a bonus measurement of how palette-dependent the current front-end
is — a transfer-readiness diagnostic in its own right.
