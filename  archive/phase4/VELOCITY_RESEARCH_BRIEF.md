# Velocity in the predicted state — research brief (world-model literature + biology)

**Question.** The perception-only SI controller failed because perceived velocity for a fast-falling bomb was
unreliable (~22% of detected bombs registered as descending); three Phase-1 encoder-side velocity levers
(motion-content, second-order, direct-velocity-head) were "use-weak" and shelved. How should an entity-centric
JEPA world model represent/use velocity for fast movers?

**Headline (both literatures converge).** Velocity is **not** a single-frame-decodable quantity. It is a
**temporally-integrated, prediction-coupled dynamical state**, seeded from a multi-frame window, carried in the
**predicted/recurrent** part of the latent, and validated by **rollout, not single-frame decode** — which is
exactly the project's existing BFO rule. The brain reaches the same design under the same constraints, and is
itself imprecise. The fix is architectural (compose existing threads), not a better instantaneous decoder.

---

## Axis 1 — World-model / ML literature: velocity lives in the predicted state

- A single Atari frame is provably insufficient for motion state — DQN stacks 4 frames specifically to make
  ball velocity recoverable. [Frame Skipping/Preprocessing for DQN](https://danieltakeshi.github.io/2016/11/25/frame-skipping-and-preprocessing-for-deep-q-networks-on-atari-2600-games/)
- In RSSM/Dreamer, motion-over-time lives in the **deterministic recurrent state** h_t, not the per-frame
  stochastic z_t; the dynamics predictor forecasts from h_t alone in imagination (no observation). [RSSM](https://www.emergentmind.com/topics/recurrent-state-space-model-rssm), [DreamerV3](https://www.emergentmind.com/topics/dreamerv3)
- ODE²VAE uses a **separate velocity encoder over a set of consecutive frames** (position from one frame,
  velocity from many) and a **second-order phase-space** (position, velocity, accel) where velocity *drives*
  position — first-order single-state can't model inertia. [ODE²VAE](https://arxiv.org/pdf/1905.10994), [analysis](https://arxiv.org/pdf/2108.04899)
- V-JEPA predicts masked spatio-temporal regions → features natively encode motion; V-JEPA 2 hits 77.3 on
  Something-Something-v2 (motion-determined labels, single-frame appearance fails). [V-JEPA](https://openreview.net/forum?id=WFYbBOEOtv), [V-JEPA 2](https://arxiv.org/abs/2506.09985)
- Transformer/SSM world models (IRIS, Genie, Mamba) carry motion in **temporal composition / recurrent hidden
  state**, not within a single frame's tokens. [IRIS](https://arxiv.org/pdf/2209.00588), [Genie](https://arxiv.org/abs/2402.15391), [Mamba](https://arxiv.org/pdf/2312.00752)

**Object-centric (most directly relevant — these are our slots):**
- In **SlotFormer**, velocity is **inferred by the transition model from a 6-frame slot history**, *not* stored
  in a single slot; SAVi keeps instantaneous dynamics in the predictor's slot-to-slot attention. [SlotFormer](https://openreview.net/pdf?id=TTeMp6953v4), [SAVi](https://arxiv.org/abs/2111.12594)
- **SAVi's warm-start correspondence ASSUMES the object is near its predicted location** — a large inter-frame
  displacement breaks the spatial overlap the predictor relied on, which is **the mechanism behind identity loss
  (and Δposition-velocity loss) on fast movers.** This *is* our 22%-descending failure. [SAVi](https://arxiv.org/abs/2111.12594)
- A single slot carrying both appearance and identity is an objective conflict → **slot-swapping, worse under
  rapid motion**; fix = decouple appearance/identity (dual-state). [Dual-State Slot Attention](https://arxiv.org/html/2606.12601v1)
- SAVi uses flow only as an **output target**; motion-as-**input binding cue** (co-motion grouping) is a
  separate, effective option. [SAVi++](https://arxiv.org/abs/2206.07764), [Motion-Guided Tokens](https://arxiv.org/pdf/2303.15555)

## Axis 2 — Hard limits of fast-motion estimation, and the fixes

- **Temporal aliasing (Nyquist):** once a fast mover's image motion exceeds half the frame rate it is aliased —
  too-slow or reversed (wagon-wheel) — and **irrecoverable from frames alone** without pre-sampling
  band-limiting. A genuine hard wall. [Aliasing](https://en.wikipedia.org/wiki/Aliasing), [Tessive](https://tessive.com/time-filter-technical-explanation)
- **Aperture problem:** a local operator recovers only the motion component along the gradient (normal flow);
  full velocity needs integration. [Aperture problem](https://www.sciencedirect.com/topics/computer-science/aperture-problem)
- **Coarse-to-fine flow fails on "small objects moving fast"** — if displacement exceeds the object's size it
  vanishes at coarse levels and leaves the local search window. RAFT's **all-pairs correlation** removes the
  bounded-window cap (at quadratic memory). [HMFlow](https://arxiv.org/pdf/2011.09654), [RAFT](https://arxiv.org/abs/2003.12039)
- A short **multi-frame window (~3)** denoises flow; an **acceleration-aware (quadratic)** model captures curved
  motion; benefit saturates ~3 frames. [multi-frame](https://arxiv.org/pdf/2303.08340), [quadratic interpolation](https://arxiv.org/pdf/2206.08572)
- **Event cameras / high-temporal-rate motion channels** sidestep the frame-rate Nyquist ceiling (µs
  resolution), recovering motion where frames cannot. [Event-based Vision survey](https://arxiv.org/pdf/1904.08405), [TimeLens](https://arxiv.org/abs/2106.07286)

## Axis 3 — Biology: human velocity perception is imprecise AND prediction-based

**Imprecise (your intuition, confirmed):**
- Best-case speed-discrimination Weber fraction is only **~5–7%, and only in a narrow mid-speed band (4–64°/s)**;
  it worsens at slow and high speeds; **naïve observers need 15–35%.** [MT log-speed code](https://pmc.ncbi.nlm.nih.gov/articles/PMC6725555/), [velocity coding](https://www.sciencedirect.com/science/article/abs/pii/004269898490141X)
- V1 detectors are **correlators / motion-energy units (Reichardt ≡ Adelson–Bergen), not speedometers**; a
  single local reading is aperture-ambiguous; true velocity is **integrated downstream in MT/V5**. [motion perception](https://en.wikipedia.org/wiki/Motion_perception), [MT speed](https://pubmed.ncbi.nlm.nih.gov/12843268/)
- Perceived speed = noisy likelihood × **slow-motion prior**; noise is **proportional to speed** and grows as
  contrast falls (Thompson effect: low contrast looks slower). [Bayesian speed](https://www.nature.com/articles/nn1669)

**Prediction-coupled (perceived motion is partly a prediction):**
- **Smooth pursuit is predictive** — ~100 ms slip latency would lag, yet trained pursuit reaches near-zero
  latency and continues through occlusion via an internal velocity estimate. [pursuit prediction](https://pmc.ncbi.nlm.nih.gov/articles/PMC1180117/), [pursuit through blanking](https://pubmed.ncbi.nlm.nih.gov/15016102/)
- **Efference copy:** perceived motion = retinal signal **minus a prediction** of self-induced motion. [corollary discharge](https://en.wikipedia.org/wiki/Corollary_discharge_theory)
- **Flash-lag / representational momentum:** perceived **position is extrapolated forward** along motion, scales
  with *perceived* (not physical) speed, and is modulated by a learned dynamics prior; even the retina
  anticipates. [flash-lag](https://www.jneurosci.org/content/40/30/5698), [perceived-speed dependence](https://www.sciencedirect.com/science/article/pii/S0042698921002285), [retina anticipation](https://www.nature.com/articles/18678)
- Motion energy is **temporally integrated over ~100–140 ms** — perceived velocity is a noise-reducing average,
  not a single-instant readout. [temporal integration](https://pubmed.ncbi.nlm.nih.gov/7975348/)

---

## Actionable implications for the architecture

1. **Stop decoding velocity from a static/single latent — it's a confirmed dead end** (both literatures) and
   partly a hard limit (Nyquist + aperture). The three shelved Phase-1 levers failed *because* they were
   encoder-side single-frame decodes. This is now principled, not just empirical.
2. **Carry velocity as an explicit per-slot dynamical sub-state** (position+velocity phase-space, ODE²VAE-style),
   **updated by the predictor / recurrent path**, seeded from a multi-frame window, and **validated by rollout**
   — exactly the BFO rule the project already holds.
3. **The fast-bomb failure is the warm-start/association catchment problem** (SAVi): the bomb leaves the slot's
   spatial catchment between binds. **Fix = motion-from-prediction:** use the world model's predicted next
   slot position (efference) to **pre-position the binder's read before re-binding**, so the association never
   has to span the full displacement. This composes the project's **efference-copy / action-conditioned
   binding** thread — not new machinery.
4. **Lean on the high-temporal-rate magno motion channel** (the project's luminance-motion stream) as the
   biological analogue of the event-camera fix — and **check whether the bomb is aliased at the current STRIDE**
   (if displacement/stride exceeds the catchment, *no decoder can help*; reduce stride or sample the magno
   channel densely).
5. **Decouple identity from appearance** so the velocity read survives appearance flicker (dual-state).
6. **Accept and exploit imprecision.** The goal is a reliable **approach signal (sign + coarse rate)**, not
   precise instantaneous velocity — humans run at 5–35% error and compensate by integration + a slow prior +
   forward extrapolation. Use the **extrapolated/led position** for control (flash-lag style), which loops back
   to the value-equivalent leading thread.

**One-line answer:** velocity should be a temporally-integrated, **prediction-coupled per-slot dynamical state**
— seeded from a multi-frame window, pre-positioned by the predictor (efference) so fast movers don't escape the
binder's catchment, read out by rollout, regularized by a slow prior, and used as a *led* position — not an
instantaneous decode. The biology says the brain had no better option either.
