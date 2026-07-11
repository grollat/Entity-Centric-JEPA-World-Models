# Claude Code — Value-equivalent direct-horizon prediction (the "imprecise path, precise hit" rollout)

**Standalone build. This is a NEW change to Part II (the world model) — it does not depend on the GATE 2/3/3.5
attention work. Do this first; the saliency and the surprise residual both sit downstream of it.**

## The goal in one line
Stop using the world model as an autoregressive next-frame integrator for the rollout. Instead, give it
**direct multi-horizon heads** that predict the decision-relevant consequence ($\Delta$value / reward event at
$t{+}T$) *directly* from the current bound state, **value-weighted** so precision is spent on the moments that
matter. A human imagining a shell hit predicts an **imprecise path yet the correct hit** — be accurate about
the consequence, vague about the path.

## Why (diagnosis — the measured red that motivates this)
The genuine predictive-$\varepsilon$ horizon sweep showed the autoregressive rollout is the precision wall: the
world-model bomb prediction is **worse than assuming the bomb is stationary until ~24 frames** —

| horizon | motion (stationary-baseline err) | world-model rollout residual | drop |
|---|---|---|---|
| 3f | 2.73px | 7.24px | −165% |
| 6f | 5.46 | 10.89 | −100% |
| 12f | 10.92 | 15.49 | −42% |
| 18f | 16.38 | 17.25 | −5% |
| 24f | 21.84 | 16.94 | +22% |

Error grows ~1px/frame on a ~7px per-step floor; composing next-frames to reach a reward event inherits all the
upstream drift. So reading positions off the rollout (and soft-collision-ing them) is precision-capped by
design.

## The reframe (and the one correction that makes it work)
This is **value-equivalent / value-aware model learning** (MuZero lineage): train the model so *reward /
value-change* comes out right, not so observations/trajectories are reconstructed.

**Critical:** reweighting the next-frame loss ALONE cannot create anchor precision — a forward rollout has no
backward influence from a future anchor; the anchor frame still inherits all upstream drift. You must let the
model **jump**: predict the consequential future *directly*, not by composing single steps. Direct multi-horizon
heads are the anchor; the value-weighting is the second half.

## What exists to build on
- `phase4/si_world.py` — `EntityJEPA` world model: `bind_cond(obs,pos,present)` → slot latents $\mathbf z$
  (d=32, NS=7 foveated role slots); `predictor(stack(win,1), action, present)` rolls slot latents one
  stride-step. This is the autoregressive predictor to AUGMENT (not delete).
- `phase4/si_world_eval.py` — binding + linear slot→position readout (`_bind_episode`, `_px`), rollout-vs-CV.
- `phase4/si_cf_perceived.py` — the CURRENT autoregressive-rollout + soft-collision saliency. This is the
  **baseline to beat** and the place the re-plumbed saliency replaces.
- `phase4/si_perceived_value.py` / `si_attention.AttnValue` — the perception-only value $V$ (AUC 0.91 on
  win/lose). This is the **$\Delta V$ source** (use stop-grad).

## The change — implement
**1. Direct multi-horizon value-change head.**
`h(z_t[e], a, T) → ΔV̂_T` : from the **bound slot latent of entity $e$** (the per-entity vector the dynamics
model already produces) plus an action embedding $a \in \{\text{act}, \text{ignore}\}$ (or the small action
set), predict the **value-change at horizon $T$ directly**, for a small set of horizons $T$.
- The head MUST read the **same entity-centric slot latent the dynamics predictor uses** — NOT a separate value
  net over global features. This is what makes it inherit the (imperfect) physics: "imprecise physics → precise
  event," not model-free.
- Horizons $T$ are **tied to a measured event timescale** (fractions of the measured median bomb-lifetime ≈58
  frames), not hand-picked.

**2. Targets.** For each state in offline episodes: realized $\Delta V_T = V(s_{t+T}) - V(s_t)$ (stop-grad
perceived $V$), and/or the binary reward event (life-lost / alien-cleared) inside $[t, t{+}T]$. Predict these
directly.

**3. Value-weighted loss.** $w = 1 + \lambda\,|\Delta V_T^{\text{stopgrad}}|$ — amplify the loss at high-stakes
moments (events are rare and far from the entity most frames; weight the anchors). Use $1+\lambda|\cdot|$ (NOT
$|\cdot|$) so a base term keeps the latent grounded. **$\lambda$ is DERIVED, not hand-set** — choose it so
high-$|\Delta V|$ frames receive a target share of the total loss mass (compute from the $|\Delta V|$
distribution). Weight source is stop-grad $V$ (no self-gaming).

**4. Keep the base dynamics/recon term** (the existing slot-JEPA + motion-recon losses) so the model still
learns physics and the path between current state and the predicted anchor remains interpolatable.

**5. Re-plumb the saliency onto the head** (replaces the decoded-position soft-collision in `si_cf_perceived`):
$\text{sal}(e) = \max_a h(\mathbf z, e, a, T) - h(\mathbf z, e, \text{ignore}, T)$ — read predicted
$\Delta V$ **directly**. Trajectory precision leaves the critical path.

## ⚠️ FIRST-CUT AUDIT (2026-06-30) — the obvious version passes TRIVIALLY. Read before building.
The first cut (`si_value_equiv.py`) scored head 0.98 vs rollout 0.51 — but it proved **nothing about
value-equivalence**. The head read current-frame ship+bomb latents (bound from TRUE positions) and the near-hit
label for a STRAIGHT-FALLING bomb is ≈ determined by the CURRENT `|bomb_x − ship_x|`. So it was current-state
geometry, no dynamics. Tells: AUC FLAT across horizons (dynamics would degrade with T); the "global control" was
ship-latent-only (couldn't see the bomb — a strawman); the path-imprecise test was vacuous (the event needs no
path). **The task must be made one where current alignment is INSUFFICIENT, and the control must be a
current-state classifier.** Mandatory changes baked into the test below:
- **Decisive control = a logistic/linear classifier on the CURRENT decoded positions** (`bomb_x−ship_x`,
  `bomb_y`, `ship_x`, velocities). The direct head MUST beat this. If it only ties, it's a current-state readout
  — NOT value-equivalence. (The ship-only "global" control is not sufficient; keep it but it is not the bar.)
- **Pick a DYNAMICS-REQUIRING outcome**, where current alignment cannot predict the event: leading a shot at the
  laterally-moving alien formation (outcome depends on lockstep motion + bullet flight), or whether a SPECIFIC
  dodge action-sequence avoids a hit. Straight-falling-bomb passive near-hit is trajectory-free — it will never
  test the claim. **Success signature: AUC becomes horizon-DEPENDENT and the current-state control FAILS.**
- **Action-conditioning must be real:** condition on the actual planned action sequence, not a global
  policy one-hot (the one-hot can't express HOW the ship dodges, which is why the first cut's saliency was weak).
- **Perception-only:** perceived-seed latents + reward/perceived labels, not true positions.

## ⚠️ SECOND-CUT AUDIT (`si_leadshot.py`, 2026-06-30) — good task, but REPRESENTATION ≠ DYNAMICS not yet split.
The lead-shot task is right (linear ctrl at chance 0.516 proves leading is required). But head 0.875 vs CV-MLP
0.726 is MOSTLY a representation win: on no-reversal frames (92%) CV is VALID and the head still wins 0.883 vs
0.731 — that can't be non-CV dynamics, it's richer scene/formation info in the latent. The only dynamics
candidate is the reversal edge (+0.07), which is n-limited (~2 SE) AND confounded ("near edge → reverses" is a
current-state fact the 5-feature control lacks). **The precision-wall claim needs FORWARD prediction > CV — so
you must hold REPRESENTATION FIXED and vary only temporal/predictive content:**
- **Decisive isolating control (do this):** compare the head's **motion-stack-bound latent** against the **SAME
  head's SINGLE-FRAME-bound latent** (identical representation/architecture, with vs without temporal info). The
  AUC lift from adding motion — *especially if it survives on reversal-in-flight frames* — IS the learned-
  dynamics effect, with representation controlled. Also acceptable: give the CV control the **same full decoded
  scene** (all entity positions + formation extent) so it isn't information-starved.
- **Power up the load-bearing subset:** the reversal-in-flight result is the whole dynamics claim — oversample/
  grow it (more episodes) so the edge isn't ~2 SE.
- Only after representation is controlled can you say "the world model carries forward dynamics beyond CV."

## Decisive experiment — the ANCHOR TEST (must separate this from a model-free shortcut)
- **(a) Beats the rollout, earlier.** Event-prediction accuracy (AUC / calibration for "hit or score within
  $T$") of the direct head **vs the autoregressive rollout** (the `si_cf_perceived` soft-collision), as a
  function of $T$. PASS = the direct head is accurate at the short/mid horizons where the rollout flatlines
  (<24f, per the sweep).
- **(b) Precise hit without precise path.** Restrict to frames where the rollout's decoded position error
  exceeds the measured floor: does the direct head still call the event correctly? This *is* the "imprecise
  path, precise hit" claim, measured.
- **(c) NOT a current-state readout.** The decisive control is a **logistic/linear classifier on the current
  decoded positions** (`bomb_x−ship_x`, `bomb_y`, `ship_x`, velocities). The direct head must **beat it**, not
  just beat the ship-only "global" control (which loses trivially because it can't see the entity). Beating the
  current-state classifier is the ONLY thing that shows the head uses learned dynamics rather than present
  alignment — and it can only happen on a dynamics-requiring outcome (above), where AUC is horizon-dependent.
- **(d) Saliency holds, per game stage.** Re-run threat-selection on the re-plumbed saliency, stratified
  **early / mid / late** (formation full+slow / depleting / few-fast-low+dense-bombs). Hold ≥ the prior 79/81%
  band, and crucially NOT degrade at short horizons.

## Discipline
- **Perception-only:** the head reads bound slots; $\Delta V$ from the perceived $V$; reward events from the
  game reward (permitted). No `g.info()`, sim-config, or true positions on the model path.
- **No hand constants:** $\lambda$ and the horizons are derived/measured (above); assert each in the report.

## PASS iff
(a) direct head beats the autoregressive rollout at event prediction and is accurate before ~24f; (b) it
predicts events even where the decoded path is imprecise; (c) entity-centric $\gg$ global control; (d)
re-plumbed selection holds per stage — all perception-only, $\lambda$/horizons derived.

## Persist
`phase4/` + a `VALUE_EQUIVALENT_ROLLOUT.md` note: the head spec, the derived $\lambda$/horizons, the four
anchor-test results (with the autoregressive-rollout baseline curve), the entity-vs-global control, and the
per-stage selection. Update `LEDGER.md`/report and memory. Headline if it lands: **a value-equivalent
entity-centric world model that predicts the decisive event accurately without a precise trajectory — the
precision wall dissolves because trajectory precision is no longer on the critical path.**
