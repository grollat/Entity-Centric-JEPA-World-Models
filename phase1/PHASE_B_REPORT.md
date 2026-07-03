# PHASE B REPORT — Entity Dynamics on Given Binding (B1)

## 1. Verdict
**PASS (qualified, robust).** With binding given by a conditional-slot scaffold, the relational
predictor learned bounce *interactions* — not linear motion, not a fed-delta crutch. Across
**80 bounce windows** it beats a constant-velocity baseline on **7 of 8** (type, reversed-axis)
geometries by **2.7–12×**, with **no systematic axis error** and the smear-creep confound
**ruled out**. The dynamics work when binding is given. This is the thesis's central claim,
demonstrated.

## 2. Config (the scaffold that made binding clean)
- **Conditional slots:** dynamic slots (ball=0, paddle=1) seeded from the sim's TRUE positions
  every frame (training scaffold + eval signal; never a model observation). Static slots learned.
- **Position-indexed binder:** each slot bilinear-samples **conv1** (RF **8px** ≪ 37px median
  inter-entity spacing → entities separable) for local binding **‖ conv3** (deep content). This
  replaced the global cross-attention that smeared. The receptive-field precheck (RF < spacing)
  was the cheap test that predicted this would work; resolution ≠ receptive field.
- Predictor: 2-timestep window, residual (Δz) + temporal-whitened align, action on the paddle slot.
- Per-slot VICReg variance (pooling is fooled by between-slot offsets), per-slot L_rate (ε-floored).
- Rollout is **crutch-honest**: seed 2 frames from true positions, then roll with **no future
  frames** — the predictor must propagate velocity from slot state.

## 3. Metrics
**Specialization (random-policy data; tracking corr(ball,paddle)=0.999 would confound it):**
| | ball_x | ball_y | paddle_x |
|---|---|---|---|
| ball-slot | 0.98 | 0.99 | **0.36** |
| paddle-slot | 0.02 | 0.09 | 0.99 |

Diagonal ✓ (off-diagonal 0.36/0.06; the 0.36 crept up from 0.12 via the deep conv3 read).
Ball-slot velocity-from-dynamics 0.92. Ball-slot predictor beats identity (0.00025 < 0.00032).

**Bounce dynamics — 80 windows, post-bounce error (sim units), predicted vs constant-velocity:**
| type | axis | n | straight | post_x | post_y | post_tot | cv_post | beats_cv |
|---|---|---|---|---|---|---|---|---|
| brick | x | 10 | 0.59 | 2.32 | 5.76 | 6.79 | 6.92 | no* |
| brick | xy | 10 | 0.87 | 3.56 | 7.64 | 9.18 | 32.0 | YES (3.5×) |
| brick | y | 10 | 0.32 | 3.56 | 4.23 | 6.12 | 37.5 | YES (6×) |
| paddle | xy | 10 | 0.51 | 1.29 | 2.55 | 3.18 | 38.0 | YES (12×) |
| paddle | y | 10 | 0.49 | 1.65 | 3.54 | 4.25 | 37.6 | YES (9×) |
| wall | x | 10 | 1.46 | 6.69 | 3.12 | 8.00 | 21.4 | YES (2.7×) |
| wall | xy | 10 | 4.61 | 6.59 | 11.6 | 13.8 | 37.0 | YES (2.7×) |
| wall | y | 10 | 0.48 | 1.77 | 2.26 | 3.15 | 39.7 | YES (12×) |

x-drift systematicity: mean post-bounce |x-err| 3.45 < |y-err| 5.03 (ratio 0.69).

## 4. Plots
- `data/bounce_phaseB_multi.png` — left: per-geometry predicted-vs-const-velocity bars (red ≪
  gray everywhere except brick-x); right: representative brick/paddle/wall trajectory overlays
  (const-velocity goes straight through every wall; predicted bends at the bounce).
- `data/bounce_phaseB.png` — single-window (tracking-0) three-curve overlay + error-vs-k.

## 5. Narrative — decision rule and the three discharged hypotheses
**Decision rule applied:** if the post-bounce residual is dominated by straight-segment baseline
drift → the lever is content (bend-sharpening); if it's a systematic reflection-geometry error →
the lever is relational. The 80-window decomposition resolves this: straight-segment drift is low
(0.3–1.5), x-drift is **not** systematic (x/y 0.69) → the residual is bend imperfection, **not** a
missing reflection law → the matching lever is **content**, not relational.

**Three hypotheses discharged by this one experiment:**
1. *"The win is one lucky window"* → DISCHARGED. 80 windows, 7/8 geometries, 2.7–12×.
2. *"The x-wander is a systematic reflection-law failure"* → DISCHARGED. Post-bounce x-error
   (3.45) is smaller than y-error (5.03); the tracking-0 x-drift was that trajectory, not a law.
3. *"The 0.36 off-diagonal smear corrupts predicted motion"* → DISCHARGED. A paddle/wall-bleeding
   ball slot would show systematic x corruption; it doesn't (x/y 0.69). The creep is cosmetic here.

## 6. Precise boundary (what is NOT yet established)
- **brick-x is UNMEASURED, not passed.** Pred 6.79 ≈ cv 6.92, but cv_post is only 6.92 there —
  constant-velocity barely diverges, so the test is *uninformative*, not a failure. We have no
  confirmation either way for side-of-brick (vx-reversal) hits; likely data sparsity.
- **One bounce per window.** Compounding across consecutive bounces in a single rollout is
  **untested** — this is the next run.
- **Partial bend.** Post-bounce residual ~3–14 sim units (~1–6px); the bend is qualitatively right
  but not exact. Bend-sharpening (content read) is a known-available refinement, deferred.
- **Given binding, not emergent.** Slots are scaffolded from true positions; emergence (Phase C)
  is held until dynamics are confirmed under chaining.

## 7. Next step / open risk
**Next run: multi-bounce (compounding) rollout** — does the per-window win hold when a single
rollout chains 2–3 bounces? Cheap, still on given-binding (clean), and answers the open dynamics
question before any structural change. Held in reserve, in order: bend-sharpening content read,
then scaffold relaxation (B2 first-frame seed via the τ ladder) toward Phase-C emergence. Do not
relax binding while compounding is open — that re-entangles two unknowns (the recurring failure
pattern of this project).
