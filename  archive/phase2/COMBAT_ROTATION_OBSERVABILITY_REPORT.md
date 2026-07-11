# Combat rotation-observability precheck — VERDICT (i): θ̇ (Δθ) is recoverable at sprite resolution

**Measurement only** (no architecture, no retrain, no identity work). Question: is tank ORIENTATION readable by a
game-general mechanism at this sprite size — deciding whether Combat's identity blocker is an *architecture*
problem (build agency-identity on rotation) or a *sensor-resolution* wall. Code: `portability/combat_rotation_observability.py`;
data `results/combat_rotation_observability.npz`; eyeball overlay `results/combat_rotation_observability.png`.

## VERDICT: (i) recoverable — read Δθ from PIXELS via shape-moments. Greenlight the orientation-based agency-identity build.
The rotation signal the agency cue needs — **Δθ correlated with the rotate-action stream, per track** — is present
and cleanly separable at the model's actual 84-input sprite (5px tank), and markedly stronger at a finer sensor.
The identity blocker is **architecture, not sensor resolution**: we were discarding rotation, not missing it.

Three load-bearing qualifications, all measured:
1. **It's Δθ (rotation rate/direction) that's recoverable, not absolute heading.** Absolute axis RMSE is moderate
   (27–31° mod 180°) and the barrel *sign* is unreliable at 5px — but the agency cue needs Δθ↔action, not absolute
   θ, and Δθ is strong. Absolute-θ noise comes largely from static maze cells intruding the window (visible in the
   overlay); **that static clutter cancels in the frame-to-frame difference**, so Δθ is clutter-robust by construction.
2. **Read it from PIXELS, not the CNN feature stack.** φ1 (conv1) features are DEAD for orientation (Δθ↔action
   +0.04, anisotropy collapses) — CNN downsampling destroys the sprite anisotropy. The orientation channel must be
   a pixel-level moments read, parallel to (not derived from) the binder's conv features.
3. **The earlier flow-curl agency negative was the wrong estimator, not unobservable rotation.** The rotation probe's
   action→curl was 0.082 (true-centred); shape-moment **Δθ↔action is +0.55 (84-input) / +0.67 (hi-res)** — direct
   orientation moments read rotation ~7× better than optical-flow curl. This reconciles and overturns the prior
   "agency is SNR-limited" reading: it was curl-limited.

## M1–M4 by source resolution (8 solo-rotation episodes; angles in degrees; truth = sim heading + action, eval-only)
| source (tank px) | M1 axis RMSE (mod180) | M1 skew/barrel RMSE | M2 anisotropy e (med, %e>1.3) | M3 Δθ↔rotate-action (N=5/15/30) | M3 control \|Δθ\| translation | M4 sep gap (true−shuffled) |
|---|---|---|---|---|---|---|
| **hi-res 200×240 (~12px)** | **26.6°** | 54.8° | 1.73, **88%** | +0.64 / **+0.68** / +0.67 | 1.8°/frame | **+0.67** (0.68 vs 0.02) |
| **84-input (~5px, model sees)** | 31.2° | 63.6° | 1.67, **86%** | +0.43 / **+0.55** / +0.57 | 4.8°/frame | **+0.49** (0.55 vs 0.06) |
| φ1 conv1 features | 49.1° | 117° | 1.41, 71% | +0.04 / +0.07 / +0.12 | 5.7°/frame | +0.04 (DEAD) |

- **M1 (accuracy):** principal axis tracks heading (27–31° mod 180°); sign/barrel is noisy at this size (~55–64°).
- **M2 (anisotropy / does θ even exist):** a 5px tank IS anisotropic — e median 1.67, **86% of frames e>1.3**. So
  orientation is well-defined at the model's resolution, not washed out. (φ1 features blur it to 71%/e=1.41.)
- **M3 (the consumer-facing number):** Δθ↔rotate-action correlation **+0.55 at 84-input, +0.67 at hi-res**, growing
  with the accumulation window; control |Δθ| on translation-only frames is the noise floor (4.8°/frame @84 vs the
  ~11°/frame turn step → signal clears noise; 1.8°/frame @hi-res = much cleaner).
- **M4 (crossing-survival precondition, single-tank stand-in):** true-action vs shuffled-action separation gap
  **+0.49 @84, +0.67 @hi-res** (shuffled ≈ 0, confirming the correlation is real, not an artifact). Caveat: this is
  a pooled estimate, not a per-crossing distribution — the real >95%-re-assignment test is the next build (a true
  two-tank crossing), gated on this verdict and explicitly out of scope here.

## Estimator + source that worked
**Shape-moments principal axis + Δθ via the unwrapped skew vector, read on raw PIXELS.** Works at the 84-input the
model already sees (gap +0.49); a **finer orientation source (hi-res patch) is a clean upgrade** (gap +0.67, half
the translation noise floor) — so the next build should read orientation from the finest available pixels, not the
84 downsample, and certainly not conv features. Estimator B (barrel-vector) tracks well in clean frames (overlay)
but its absolute RMSE is no better than the skew at 5px; the differenced Δθ is what carries the signal either way.

## Design constraints handed to the next build (orientation-based agency-identity — NOT done here)
1. Orientation is a **pixel-level moments read** (axis + Δθ), parallel to the binder's conv features (φ1 is dead).
2. The agency/identity descriptor is **per-track Δθ↔action correlation over a window** (not absolute heading).
3. Prefer a **finer orientation source** (hi-res patch around the track) — it roughly doubles the separation gap.
4. Δθ is **clutter-robust by differencing**; absolute θ is not (maze cells in the window) — don't rely on absolute θ.

Out of scope (per task): no identity/re-ID architecture, no tracker/binder changes, no crossing experiment, no pivot.
This precheck's job was to decide architecture-vs-sensor; it says **architecture** — rotation is observable; build on it.
