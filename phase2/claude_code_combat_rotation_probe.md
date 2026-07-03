# Claude Code — Rotation probe: does curl-of-local-flow recover per-entity angular velocity? (MEASURE ONLY)

## Why
Combat's effector ID sits at chance (~56%) because agency is probed by action→**displacement**, and a
tank mostly **rotates in place** — net translation ≈ 0, so the probe sees nothing. But a rotating rigid
body produces a flow field that is almost pure **curl** localized to its body (edge/barrel pixels sweep
tangentially). Biological vision reads exactly this: MT gives local motion vectors, **MST/MSTd** reads
the *structure* of the flow (rotation / expansion / shear) — and rotation is the **curl (vorticity) of
the velocity field** (the Koenderink first-order flow decomposition: flow = translation + divergence +
curl + shear). So the rotation signal is physically present in the pixels; we just don't compute it.

Before touching the seed or the agency detector, answer the one feasibility question the object scale
raises: **at a 5px tank, does curl-of-local-flow actually track true angular velocity above noise?** If
yes, the pose channel + the agency fix both follow. If no, the blocker is motion-field resolution, not
the idea — and we'll know that cheaply.

## Scope (exactly this — a measurement, not a build)
Compute a per-entity curl signal from local optic flow and correlate it with the sim's true angular
velocity (eval-only). Do **NOT** modify the seed, the binder, the agency detector, or train anything.
This run only decides whether the rotation channel is recoverable.

## Method
1. **Local flow.** Around each tank's keypoint, estimate a dense local optic-flow field on the **fine
   scale** — pixel-space (e.g. Lucas–Kanade / Farnebäck) and/or the φ1 motion features (RF 8). Integrate
   over a short window (a few frames) to raise SNR on the tiny object. Use a window large enough to cover
   the tank body even given the 10–14px keypoint error (curl of a rigid rotation is ~translation-
   invariant, so the probe is *deliberately decoupled* from the localization problem — note this).
2. **First-order decomposition per entity.** From the windowed flow field compute, over the support
   region: **curl** $\omega=\partial v_y/\partial x-\partial v_x/\partial y$ (signed angular velocity),
   **divergence** $\nabla\!\cdot v$ (expansion), and **mean translation** $\bar v$. Report all three —
   curl is the claim, the other two are the controls.
3. **Target (eval-only).** Combat tanks carry orientation in state; compute the true per-frame angular
   velocity. NEVER feed orientation in — it is the held-out target only.
4. **Score.** Per entity: **sign-accuracy** (does $\mathrm{sign}(\omega)$ match true rotation direction,
   vs 50% chance) and **magnitude correlation / R²** ($|\omega|$ vs $|\dot\theta_{\text{true}}|$).
   Report the distribution, not just the mean.

## Controls (the confound is "curl just reads motion magnitude")
- **Translation control:** a purely *translating* tank (no rotation) must give curl ≈ 0 while its
  translation term is large. If curl rises with translation, the channel isn't isolating rotation — it's
  a motion-magnitude detector. This is the decisive control.
- **Stationary control:** no motion ⇒ curl ≈ 0 (the noise floor). Report it; the rotation signal must
  clear it.
- **Decomposition check:** rotation loads on curl, translation on $\bar v$, any zoom on divergence —
  confirm the three channels are separable, not entangled.
- **Object-scale honesty:** report how many flow samples the ~5px tank affords, and the curl quality vs
  flow scale (pixel vs φ1) and temporal window. This is the resolution-floor question from the caveat.

## Decision (pre-registered)
- **PASS** — curl sign-accuracy well above chance AND magnitude correlates with true $|\dot\theta|$ AND
  the translation control stays near zero ⇒ rotation is recoverable at object scale. Then (separate run)
  add the per-entity curl channel and re-pose agency as **action→(translation, curl)**; also report here
  the preview number: **action→curl R² vs action→displacement R²**, to confirm the effector would lift
  off the 56% floor.
- **FAIL** — curl can't track $\dot\theta$ above the stationary/translation noise floor ⇒ the bottleneck
  is **motion-field resolution at object scale**, not the concept. Localize it (finer flow / sub-pixel /
  longer window, or genuinely too few samples for 5px) and stop — do NOT build the agency fix on a signal
  that isn't there.

## Do NOT
- Do NOT feed the sim's orientation as input — eval-only target.
- Do NOT bake a Combat/tank template; the curl operator is generic (any rigid rotator, any game). No
  pixel-value masking.
- Do NOT modify the seed / binder / recipe / agency detector in this run — measurement only.
- Report per-entity distributions and the controls, not a single pooled correlation (the translation
  confound hides in the pool).

## Persist
`results/combat_rotation_probe.npz`: per-frame per-entity curl / divergence / translation, true angular
velocity, sign-accuracy + magnitude R², stationary & translation control curls (noise floor), the
flow-scale × temporal-window ablation, and the action→curl vs action→displacement R² preview. Write a
short verdict block into `SEED_ROBUSTNESS_REPORT.md` (Combat rotation section).

## Transferable result
Either **"curl-of-local-flow recovers per-entity angular velocity at object scale"** — an emergent,
game-agnostic, neuroscience-grounded (MST/MSTd, vorticity of optic flow) **pose-change channel** that
also rescues agency for rotating effectors via action→curl — or **"object-scale rotation is below the
motion-field resolution floor"**, banked with the evidence that says so. Both are honest; neither builds
the orientation fix on an unmeasured signal. This is the first of the three Combat fixes (rotation), run
as a cheap precheck before any architectural change.
