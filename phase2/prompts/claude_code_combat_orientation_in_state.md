# Claude Code — Combat build-4: orientation in the slot STATE (pose-aware world model)

## Why
Build-3 showed the redundancy mechanism is correct but agency-use is starved, and the cause is
representational, not routing: the slot state carries position, and the action barely moves position
(rotate-in-place ≈ 0 position effect; translation 2px/frame, noisy). But the action moves **orientation**
strongly (build-2: action→Δθ +0.55 on the 2× foveated read). The fix is on the STATE side: put a
per-frame **orientation feature** into the slot, read from pixels at the seeded position. This (a) gives
the action a strong, learnable target (action→Δθ), (b) makes Combat's *position* dynamics learnable —
tanks move along their heading, so action→Δθ→Δposition becomes a chain once heading is in the state, and
(c) raises the slot batch-variance (build-3: ss 0.001–0.006 vs ~0.05 needed) that made the slot→position
readout ill-conditioned and blew up the rollout (2000–6000px on a 200px field). One change targets all
three. Conv features are DEAD for orientation (build-2), so it MUST be a fine-pixel read.

## The mechanism
1. **Orientation read $\mathbf{o}(\vp_k)$** at each seeded position $\vp_k$: on a **2× foveated patch
   cropped from the NATIVE render** (not upsampled 84×84) and **motion-masked** (isolate the entity from
   static clutter — the build-2 recipe), compute the local second-moment tensor and encode it as the
   continuous, wrap-free vector
   \[ \mathbf{o}=\big[\,m_{20}-m_{02},\ 2m_{11}\,\big]\quad(\propto[\cos 2\theta,\sin 2\theta]\ \text{scaled by anisotropy}). \]
   Use the tensor components, **NOT a raw angle** (an angle jumps at the wrap and has a 180° ambiguity);
   the magnitude is the anisotropy = a built-in **confidence** signal, so near-isotropic / uncertain reads
   are naturally down-weighted and the tracker's persistence carries a momentarily-still tank.
2. **Concatenate into the binder input** (Eq.~bind):
   $\vz_k=g_\phi(\mathcal{B}(\Phi^1,\vp_k)\Vert\mathcal{B}(\Phi^{\ell_c},\vp_k)\Vert\gamma(\vp_k)\Vert\mathbf{o}(\vp_k))$.
   The slot state now carries pose.
3. **No separate Δθ:** once per-frame orientation is in the slot, the predictor's existing $w{=}2$ window
   exposes the orientation *difference* exactly as it already gets velocity from the position difference.
   Nothing new in the predictor's relational layers.
4. **Readout** now decodes (position, orientation) from the slot.
5. **Keep the action injection unchanged** — soft-routed into the effector slot's input. Do **NOT**
   broadcast the action into the relational/attention layers (anti-causal: non-effectors don't respond to
   your action; re-opens the action-broadcast failure fixed on Pong). The fix is the state, not the
   routing.
6. **Seed effector detection** scores agency as action→(Δposition, Δθ) — consistent with the state now
   carrying orientation (the already-banked agency form).

## Decisive gate (cheap, readout-free, FIRST) — does the model finally USE the action?
Retrain the predictor with orientation in the state, then measure in **slot space** (no readout, so the
ill-conditioning can't confound it): the effector slot's predicted **Δθ under true-action must clearly
beat NOOP**, well above build-3's ~30% position-only action-use. This is the pass/fail — it asks whether
orientation gave the action something strong to drive. Report per-slot, true-action vs NOOP vs CV.

## Then (only if the decisive gate passes)
- **Readout conditionability:** does adding orientation raise the slot batch-variance (toward the ~0.05
  the readout needs), and does the **pixel rollout stop blowing up** (build-3: 2000–6000px → competitive)?
  Report state variance and pixel rollout error.
- **Dynamics:** does the (position, orientation) predictor beat the position-only model and CV on Combat
  rollouts — i.e. does carrying heading make the rotate-then-thrust motion predictable?
- **No-regression (REQUIRED):** Breakout/Pong entities are axis-aligned / barely rotate, so $\mathbf{o}$
  is near-zero/low-confidence there; the added channel is additive and must not move the closed-game gates.
  Report effector-hit + binding/dynamics before/after.

## Pre-registered off-ramp
If the decisive gate FAILS (action→Δθ ≈ NOOP in slot space *even with orientation in the state*), the
action genuinely fails to drive the model's orientation — a deeper representational/learning problem —
STOP and report it precisely (don't chase the pixel rollout). If the gate passes but readout-variance
doesn't rise enough to condition the rollout, that isolates the residual to the slot→position readout
(the known precision ceiling), separately from agency.

## Do NOT
- Orientation from **pixels** only (conv/φ¹ dead); **tensor encoding**, not a raw angle; **motion-masked**,
  **foveated native crop** (not upsampled 84×84).
- Action stays soft-routed to the effector input — do NOT broadcast it to the attention layers.
- No tank/barrel/value template; the moment tensor is the generic anisotropic-object read
  (Space-Invaders-unchanged).
- Architecture FROZEN except the binder input, the readout, and the retrained predictor — run the phase-1
  regression (the base Breakout model must load + predict unchanged, as build-3 verified for `route=`).
- Per-slot distributions; decisive gate is slot-space (readout-free), never the blown-up pixel readout.

## Persist
`results/combat_orientation_state.npz`: slot-space action→Δθ true vs NOOP vs CV (the gate), slot
batch-variance before/after, pixel rollout error before/after, (position,orientation) dynamics vs
position-only/CV, Breakout/Pong no-reg. Update `SEED_ROBUSTNESS_REPORT.md`, `LEDGER.md` (orientation-in-
state row + the agency-form-end-to-end note), `PHASE3_COMBAT_PLAN.md`, memory.

## Transferable result
A **pose-aware** entity-JEPA: the slot state carries orientation (a foveated, motion-masked, confidence-
weighted second-moment tensor read from pixels), making the action-conditioning strong (action→Δθ), the
heading-conditioned position dynamics learnable, and the state code high-variance enough to condition the
readout — all game-general, reused by any anisotropic-entity game, and the prerequisite the deferred
aiming/precision arc needs (where the effector points). Or a clean, precise localization of the residual
(action still fails to drive orientation in-model, or the readout ceiling persists) — banked with the
slot-space evidence that says which.
