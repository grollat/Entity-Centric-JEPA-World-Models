# Claude Code — Hard-selection stability: does the discontinuity bite? (3 games × 3 metrics)

## Why
The rule-based adaptive read is non-differentiable: as entity spacing crosses a layer threshold, the
content read JUMPS ($\varphi^3\!\to\!\varphi^2$), so the slot encoding is discontinuous in geometry.
The worry is rollout flicker (entities drift across a boundary $\Rightarrow$ the layer flips
frame-to-frame $\Rightarrow$ prediction jitter) and sensitivity to keypoint noise near boundaries. This
experiment turns the worry into evidence and decides whether Stage B (the soft, continuous blend) is
needed — or whether a one-line hysteresis safeguard suffices, or whether it doesn't bite at all.

## Setup
Run crutch-honest rollouts (seed 2 frames, predict forward, no future frames) on each game, with each
variant, using the **Part-1 calibrated rule** (deepest-separable, neighbour-extent calibrated, no
$s_{\text{self}}$). Geometry from the **observed** seed (keypoints) — realistic deployment, since
perception noise is part of the flicker mechanism. (Optional: also run with known geometry to separate
the two flicker sources — pure discontinuity vs keypoint-noise-driven.)

**Games (rows of the table, three regimes):**
- **Breakout** and **Pong** — normal play; the rule mostly reproduces fixed and flips only on the ball's
  approach (note: that approach coincides with the *bounce*, so flips at the dynamically-important moment).
- **Scale-varying sim** (the Stage-A test layout, different-size entities) — where the rule flips
  frequently; the decisive regime for the discontinuity.

**Variants (compared within each game):**
- **fixed** $\varphi^1/\varphi^3$ (no flips, the baseline).
- **hard-adaptive** (the Part-1 rule).
- **hard-adaptive + hysteresis** — sticky selection: hold the previous content layer unless the geometry
  crosses the boundary by a margin $\delta$ (or the new layer's calibrated separability is clearly better).

## Metrics (the three columns)
1. **Flip rate** — fraction of rollout frames where a slot's selected content layer changes (per slot,
   then aggregated). Report per game.
2. **Jitter at flips** — the thing the worry is about, measured two ways:
   - representation: $\lVert z_t-z_{t-1}\rVert$ at **flip** frames vs **non-flip** frames (ratio);
   - prediction: the rollout-error spike (or $\lVert \hat z_{t+1}-\hat z_{t}\rVert$) at/around flips vs
     baseline. Large $\Rightarrow$ the discontinuity propagates to the prediction.
3. **Rollout error vs fixed** — trajectory error against truth, hard-adaptive vs fixed. Does the
   discontinuity make adaptive \emph{worse} than plain fixed despite separating better?

## Output (the table)
A single table, rows = {fixed, hard-adaptive, hard-adaptive+hysteresis} $\times$ games {Breakout, Pong,
scale-varying}, columns = {flip-rate, jitter@flip (repr / pred), rollout-error vs fixed}. Per-slot
distributions behind each cell, not just pooled means.

## Reading (pre-registered)
- **Jitter@flip large AND rollout error $>$ fixed (esp.\ scale-varying) AND hysteresis doesn't fix it**
  $\Rightarrow$ the discontinuity bites $\Rightarrow$ **Stage B (soft blend) is motivated** — and this
  table is its motivating gate.
- **Hysteresis removes the jitter** $\Rightarrow$ ship rule + hysteresis; Stage B optional.
- **No jitter anywhere (flips smooth, error $\le$ fixed)** $\Rightarrow$ the worry doesn't materialize;
  ship the rule-based read as-is.

## Do NOT
- Use the Part-1 *calibrated* rule, not the v1 buggy threshold ($s_{\text{self}}$/extent-matched).
- Report per-slot distributions, not pooled means only (a flip on one slot in one bin can be hidden).
- Don't conflate the two flicker sources — if you run known vs observed geometry, report both so
  perception-noise-driven flips are separable from real boundary-crossings.
- This is a robustness check on a working component; do not expand it into re-tuning the rule.

## Persist
`results/adaptive_stability.npz`: per (game, variant, slot, frame): selected content layer, flip flag,
$\lVert z_t-z_{t-1}\rVert$, per-step rollout error; plus the assembled table and the per-slot
distributions behind each cell.

## Transferable result
Either evidence that the hard rule's non-differentiability is harmless in practice (ship it, defer Stage
B) or a concrete, motivated case that the discontinuity causes rollout jitter (build Stage B's soft blend
with this as the gate) — with hysteresis tested as the cheap middle ground. Measured on three regimes so
the answer isn't hidden by Breakout/Pong's mildness.
