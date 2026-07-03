# PHASE A REPORT — Latent Validity

## 1. Verdict
**PARTIAL.** The encoder-side fix worked decisively (the motion sensor was swapped,
laziness at the encoder is broken, velocity is recovered). The predictor-side goal did
**not**: the ball-motion signal is a *tiny fraction of the latent magnitude*, so the
predictor cannot beat an identity baseline and the latent rollout is not yet meaningfully
predictive. Latent validity in the sense of "rollable/plannable dynamics" is **not** met.

## 2. Config diff (vs the prior `entity_jepa_pred.pt`)
- Anti-laziness mechanism: replaced grounded future-pixel prediction (`lam_pred`) with the
  **temporal regularizer** `L_rate`+`L_auto`, fed by a **blob-track** scene-motion sensor
  (optical flow was dead for the 2px ball: corr −0.02; blob-track 0.98).
- Predictor: **2-timestep input window** (velocity lives in slot differences; the 1-step
  window made identity-prediction optimal — the suspected cause of v3's laziness).
- Loss: `25·align(stop-grad, multi-step k=5) + 50·recon(motion-weighted, frame-diff mask)
  + 25·var + 1·cov + 25·L_rate + 10·L_auto`. Stride 3 (set for velocity/bounce, not flow).
- 2000 steps, batch 48, ~1.08 it/s on MPS.

## 3. Metrics
| metric | gate | observed | baseline | pass |
|---|---|---|---|---|
| blob-track sensor: corr(φ, true ball disp) | > 0.5 | **0.98** | flow −0.02 | ✅ |
| corr(‖Δz‖, φ) — L_rate working | ≥ 0.5 | **0.938** | — | ✅ |
| CNN velocity mlpR² (objective not degraded) | ≥ 0.45 | **0.563** | pred-model 0.563 | ✅ |
| velocity from slot dynamics (2-timestep) mlpR² | ≈ CNN ceiling | **0.500** | ceiling 0.563; v3-lazy 0.22 | ✅ |
| slot position linR² (context, not a binding claim) | — | 0.798 | v3 0.585; pred 0.873 | — |
| emb_std (no collapse) | [0.9, 1.1] | **0.747** | — | ❌ low |
| identity: inv_pred < inv_identity | predictor beats identity | inv_pred 0.00142 **>** inv_id 4e-6 | — | ❌ |
| identity: inv_identity ≥ ~5% target_var | not ~0 | 4e-6 vs 0.547 (~0.001%) | — | ❌ |
| increment persistence a_j vs ρ_target (L_auto) | a_j ≥ ρ_target | a≈ −0.01 vs ρ 0.9 | — | ❌ |
| rollout rel-MSE(k5) ≤ 1.5·rel-MSE(k1) | flat | 0.00 flat | — | ⚠️ misleading (see §5) |

## 4. Plots
- `data/dz_phi_scatter.png` — ‖Δz‖ vs ball displacement φ (corr 0.94). *Proves L_rate locked
  latent change onto real ball motion.*
- `data/bounce_phaseA.png` — bounce-window rollout. *Inconclusive: the position readout is
  locally poor in the brick region (bind-ceiling err ~48), and the bounce-bending test is
  Phase-B territory (needs clean slots). Not a Phase-A gate.*
- rollout rel-MSE per step: flat ~0.00 across k1..k5 (but see §5 — static-dominated).

## 5. Honest narrative
**What worked.** (a) The sensor abstraction: blob-track φ correlates 0.98 with true ball
displacement where Farneback flow scored −0.02 — flow's failure was the wrong front-end for
a tiny textureless object, not a broken idea. (b) `L_rate` broke encoder laziness: ‖Δz‖
now tracks ball motion at 0.94, velocity from slot dynamics hit **0.50** (best ever, = CNN
ceiling; v3-lazy was 0.22), and position rose to 0.80. The encoder genuinely tracks the ball.

**What didn't, and why.** `inv_identity` ≈ 4e-6 vs `target_var` 0.547 means the per-step
latent change is ~1e-5 of the latent's energy — the ball-motion signal is **real but tiny**,
swamped by the static wall/paddle/background component. Therefore: the predictor cannot beat
identity (predicting "copy forward" nails the dominant static part; the tiny dynamic part is
below its noise floor), and `L_auto` can't make the increments persistent (a≈0) because the
increment IS mostly noise around a tiny signal. The rollout rel-MSE of 0.00 is an artifact of
the same imbalance — it divides by the full ‖z‖², dominated by the static part that any
predictor (even identity) preserves; it never tested the dynamic component. The **identity
baseline is the honest metric**, and it says the predictor adds nothing yet.

**Net:** encoder-side latent validity (non-lazy, velocity-carrying) ✅; predictor-side latent
validity (dynamics that beat identity, rollable/plannable) ❌.

## 6. Next step / open risk
The blocker is the **static/dynamic magnitude imbalance** in the latent. Candidate fixes
(cheapest first, validate before a long run):
1. **Supervise the increment, not the absolute next latent** — make the align loss predict
   Δz (or normalize per-dim by its temporal std) so the tiny dynamic component isn't dominated
   by the static part in the MSE. This directly addresses the "predictor = identity" failure
   and likely fixes `L_auto` too.
2. **Whiten/normalize the latent** (per-dim temporal standardization) before the prediction
   loss, so static dims don't absorb the gradient.
3. Tune `λ_var` up (emb_std 0.75 → target ~1.0) and re-balance `L_auto`.
4. The cleanest structural fix is **per-slot prediction on per-entity slots** (Phase B): once
   the ball owns a slot, that slot's whole change IS the dynamic signal — no static swamping.
   This argues for bringing the Phase-B conditional-slot scaffold forward.

Open risk: the static-swamping may be intrinsic to matching whole-latent ‖Δz‖ on tiled slots;
if increment-supervision (fix 1) doesn't make the predictor beat identity, the scaffold
(Phase B) is the real unblock and should lead.
