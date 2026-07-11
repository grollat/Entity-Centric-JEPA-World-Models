# Combat foveation sweep (build-2 Stage-0b) — the A-vs-B decider: adopt MODEST foveation (2×, moments)

**Measurement only** (no crossing mechanism, no build). Stage-0 showed the orientation-agency Δθ↔action cue needs
the motion-mask + finer-than-5px; this sweep quantifies the minimum resolution and best estimator on REALISTIC
mixed (translation+rotation) play, all motion-masked. Code `portability/combat_foveation_sweep.py`; data
`results/combat_foveation_sweep.npz`.

## Result table (Δθ↔action corr | rotate |Δθ| / translation-control °/frame | verdict)
clean = corr ≥ +0.50 AND rotate|Δθ| > 2× the translation-control floor (the 5px wall: 15.5° ≈ 15.6° = dead).

| factor (tank px) | moments | barrel-vector | temporal-stack |
|---|---|---|---|
| 1.0× (~5px, **native**) | +0.36, 15.5/15.6° **dead** | +0.20, 22.1/19.1° dead | +0.19, 20.4/16.2° dead |
| 1.5× (~7.5px) | +0.46, 13.5/4.5° marg | +0.21, 30.9/10.3° dead | +0.05 dead |
| **2.0× (~10px)** | **+0.55, 11.5/2.0° CLEAN** | +0.35, 31.7/21.5° dead | +0.31 dead |
| 2.5× (~12.5px) | +0.56, 12.1/1.7° CLEAN | +0.33, 26.4/8.3° dead | +0.15 dead |
| 3.0× (~15px) | +0.56, 10.2/1.1° CLEAN | +0.11 dead | +0.41, 12.5/4.0° marg |

## Findings
1. **No estimator clears native 5px (1×).** All dead — rotation Δθ ≈ translation jitter (~15–22° both). Foveation
   IS required; the best-case "no foveation" is ruled out by measurement.
2. **moments is the estimator; barrel-vector is dead at every resolution.** This answers the open question (does
   the directional-extremum beat the covariance axis at low res?) — **no.** The barrel-vector's rotation Δθ is
   large (22–32°) but so is its translation noise (8–21°) → no separation. The principal-axis moments win.
   Temporal-stack is dead/marginal (translation smears the accumulation), as expected.
3. **Minimum viable = 2× (~10px), moments:** corr +0.55, rotation 11.5° ≫ control 2.0° (~6× separation). 2.5×/3×
   don't improve corr (+0.56) — **2× is the knee.** A MODEST foveation, not heavy.

## Pre-registered decision → recommendation
Clean only at ≥2× (≤~2× band) ⇒ **adopt foveation at the minimum factor 2× (moments)**, then build the crossing
mechanism. Foveation here = sampling a 2×-finer pixel patch (~10px tank) at each tracked object's position for the
ORIENTATION channel only — a standard active-vision primitive (the project already adopted the C2 microsaccade for
robotic-vision HW), game-general (foveate any tracked object in any game), pixels-only, and a SEPARATE channel that
never touches the 84×84 binder. The commitment is now a number (2×), not a leap; and it is moderate, not the ≥3×
"sprite below the floor" regime that would have pointed to a deeper agency route / Space Invaders pivot.

**Go/no-go is the user's** (a sensor-model commitment): adopt 2× foveation → build Stage-1 (foveated motion-masked
moments Δθ → per-track descriptor → re-assign identity at crossing-exit) and run the decisive crossing-survival +
decorrelated separation gate; or decline foveation → the deeper action-history→trajectory-predictability agency
route, or Space Invaders for N=3. STOPPED here for that decision (measurement only).
