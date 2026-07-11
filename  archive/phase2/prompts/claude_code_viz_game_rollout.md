# Claude Code — viz: the model playing with ALL its predictions overlaid

## Goal
Render `phase1/results/game_rollout.gif`: the **fully de-scaffolded model (rungs 1–3) playing Breakout
closed-loop**, with everything it predicts drawn on top — so you can watch the whole pipeline think:
pixels → pixels-only seed → slots → imagined rollout (trajectory + bounces + brick depletion) →
field coupling routing → control. This is an explainability/figure asset, not a gated experiment.

## The honest rules (non-negotiable — these make it a real viz, not a mock)
1. **Predictions are the model's own imagined rollout**, produced by rolling the model forward from the
   current state (the same WM rollout the controller uses) — NEVER the true future drawn backwards.
2. **Show prediction vs reality.** Overlay the predicted K-step ball path AND the path that actually
   happens. The drift between them is the precision story — do NOT hide it; it's the most honest and
   informative part of the figure.
3. **Field routing is shown FUNCTIONALLY**, not by ‖corr‖. If you draw per-slot field interaction,
   measure it as effect-on-prediction (the rung-3 functional metric) — magnitude mis-reads as
   paddle-routed (the banked lesson). Label it "functional influence."
4. Pixels-only on the model path; true state only for the "actual" overlay (clearly distinguished from
   the predicted overlay).

## What to render — per control step
Reuse the closed-loop WM controller from `jepa/g3b_winsweep.py` (it already rolls the model + picks the
action) and the overlay/figure style from `jepa/viz_slots_gif.py`.

**Left panel — the game with overlays (on the upscaled 84×84 / world frame):**
- **seed keypoints** (hollow): the pixels-only TransporterSeed ball + paddle — *where the binder reads*.
- **decoded slot positions** (filled): ball-slot→(x,y), paddle-slot→x via the fitted readout — *what the
  slots encode*. (hollow≈filled = the binding is honest.)
- **imagined ball trajectory** (predicted): the model's K-step rollout from now — a fading
  line/dots, with **predicted bounce points** marked (where predicted vy/vx reverses: wall / paddle /
  brick).
- **actual trajectory** (faint, distinct color): where the ball really goes over those K steps — so the
  drift is visible.
- **predicted brick depletion**: cells the imagined rollout retires (the field write), highlighted vs
  the true current board (ghost-bounce / pass-through visible).
- **chosen action** (small arrow/text) + bricks-cleared / step counter.

**Right panel (optional but high-value):**
- the **slot-encoding heatmap** (5×32) from `viz_slots_gif` (slot0=ball … slots2–4 static), so you see
  the entity-centric latent live.
- a small **per-slot functional field-influence** bar — showing the gated coupling fires on the ball
  slot (the emergent routing, rung-3) and is ~inert on paddle/static. Functional metric only.

## Output & mechanics
- Save to `phase1/results/game_rollout.gif` (mkdir the dir). Pick an episode/seed with a few bounces and
  at least one brick break so the predictions are interesting; ~100–150 frames, duration ~80ms.
- Models: the fully de-scaffolded stack — base `entity_jepa_phaseB1_motion.pt` + the gated field coupling
  (`jepa/gen3_gated_coupling.pt` or whatever the rung-3 run saved) + `TransporterSeed` (pixels-only).
  Use the gated coupling so the routing overlay reflects the current architecture.
- Keep the K-step prediction horizon modest (the precision ceiling means long horizons drift — that's
  fine to show, but pick K so the figure is legible, e.g. the same horizon the controller plans over).

## Guardrails
- No faked overlays: if a quantity isn't actually predicted by the model, don't draw it as a prediction.
- Predicted vs actual must be visually distinguishable and both present.
- Functional routing only (not magnitude).
- This is a figure; it changes no model code and trains nothing.

## Artifacts
`jepa/viz_game_rollout.py` · `phase1/results/game_rollout.gif`. Reuses `g3b_winsweep` (control + rollout)
and `viz_slots_gif` (overlay/heatmap style); no training.
