# Claude Code — GATE 6: a usable velocity signal carried through the architecture (binder → predictor → planner)

**Goal.** Fix the blocker that killed the perception-only controller: perceived velocity for fast movers is
unreliable (~22% of detected bombs registered as descending), so the planner can't tell a descending bomb from
a static same-column blob and dodging is unlearnable. Build a **usable velocity/approach signal** carried at the
RIGHT place in the architecture — incrementally, validating at each stage — and **retest the planner's
decisions** at the end. This is **general infrastructure** (every game has a fast mover whose approach must be
read: Pong/Breakout ball, Combat shell, SI bomb, PacMan ghosts), not an SI patch.

**Read first:** `phase4/VELOCITY_RESEARCH_BRIEF.md`. The two-axis research (world-model lit + biology) converges:
velocity is NOT single-frame-decodable — it is a **temporally-integrated, prediction-coupled per-slot dynamical
state**, seeded multi-frame, carried in the predicted/recurrent path, validated by ROLLOUT. The fast-mover
failure is the **warm-start catchment problem** (the object leaves the binder's spatial catchment between binds,
SAVi-style). The fix **composes existing threads** (efference-copy / action-conditioned binding + the magno
motion channel), it is not new machinery. Phase-1 already shelved encoder-side velocity decode (three
"use-weak" levers) — do NOT retry that; the signal lives in the PREDICTED state.

## GOVERNING RULES
- **Perception-only:** velocity comes from perception + the model's own prediction — never `g.info()`/true
  velocity/sim-config. Test: "would it run with `g.info()` deleted?"
- **General, not SI-specific:** the velocity mechanism must be one code path that runs on all 5 games (only
  sim/action/reward game-specific). Validate the sign-recovery on the fast mover as a general capability.
- **No hand constants / transferable:** window length, stride, catchment radius, slow-motion prior strength are
  **measured/derived** (per the brief's transferability bar), not hand-set; assert each in the report.
- **Validate dynamics by ROLLOUT, never single-frame decode** (the BFO rule).

## Build incrementally — stop at the first red sub-gate and re-diagnose.

**GATE 6.0 — Aliasing diagnostic (cheapest; it BRANCHES the plan).**
Measure the fast mover's **per-stride displacement** vs the binder's **spatial catchment** (the warm-start read
radius / the proposer association radius, ~0.18 in `si_perceived_value.perceive`; STACK=4, STRIDE=3 in
`si_world`). Sweep window/stride and report where the **descending-sign recovery** for the bomb jumps above 22%.
- **If displacement > catchment (ALIASED):** this is a SAMPLING problem — no decoder/representation fix can
  help (Nyquist). Branch to the magno high-temporal-rate motion channel (M1 luminance-motion) and/or a denser
  stride, THEN proceed. 
- **If displacement ≤ catchment:** it's a REPRESENTATION problem — proceed to 6.1.
*PASS = we know which regime we're in, and the measured window/stride/catchment that captures the mover.*

**GATE 6.1 — Velocity sub-state in the BINDER (seeded multi-frame + motion-from-prediction pre-positioning).**
Give each slot an explicit **velocity sub-state** (a position+velocity phase-space per slot, ODE²VAE-style),
seeded from the multi-frame window. Crucially: use the predictor's **predicted next position (efference) to
PRE-POSITION the binder's read before re-binding**, so the bind never has to span the full displacement — the
biological predictive-pursuit fix, and a reuse of the Combat action-conditioned-binding thread.
*PASS iff:* the bomb's **descending-sign recovery jumps from 22%** to a usable bar (target: approach detection
near the 91% raw-detection rate, or clearly enough for control); validated by rollout (the slot's velocity
predicts its next position), NOT single-frame decode. Decouple identity from appearance if slot-swap interferes.

**GATE 6.2 — Velocity USED by the PREDICTOR (it propagates; beats the stationary baseline).**
The predictor must consume the slot velocity to propagate position forward. Unlike the SI lateral case (static-
inferable → stationary baseline won), the **bomb descent is NOT static-inferable**, so a velocity-carrying
predictor should now **beat the stationary baseline** on multi-step bomb-position rollout.
*PASS iff:* rolling the predictor predicts the descending bomb's trajectory / time-to-approach **usably and
beats stationary** over the horizon (report error vs stationary and vs CV per horizon).

**GATE 6.3 — Approach signal to the PLANNER.**
Feed the planner a **reliable approach signal** derived from the velocity-carrying rollout — the **led /
extrapolated position** and/or time-to-approach (flash-lag style: use the predicted position, accept
imprecision — target sign + coarse rate, not exact velocity). Re-plumb the GATE-1 counterfactual-reward saliency
onto this velocity-correct rollout if used.
*PASS iff:* the planner's state now contains an approach signal that **separates descending from static** (the
exact information it lacked) — measure the separability directly, before retraining the policy.

**GATE 6.4 — RETEST the planner's decisions (the dodge that failed).**
Re-run the AWR controller (`claude_code_si_close_awr_controller.md`) with the velocity-carrying state. The GATE-4
failure was **0% won / 92% got-hit / 22% descending**.
*PASS iff:* got-hit **drops substantially** and win-rate rises above the random/dodge floor toward the geometric
(100%) / oracle-attention (95%) references — i.e. the velocity fix **resolves the control bottleneck**. Report
the honest gap. (If 6.1–6.3 pass but 6.4 doesn't, the remaining gap is policy/attention, not velocity — a clean
separation.)

## Persist
`phase4/` + a `VELOCITY_CHANNEL_REPORT.md`: the aliasing-regime verdict (6.0), the sign-recovery jump (6.1), the
predictor-beats-stationary curve (6.2), the planner separability (6.3), and the **before/after controller
numbers** (6.4) vs the references. Assert the measured (not hand-set) window/stride/catchment/prior. Update
`LEDGER.md`/memory and the paper. **Headline if it lands:** a prediction-coupled per-slot velocity channel —
efference pre-positions the binder so fast movers stay in catchment, the predictor propagates it, the planner
reads a led approach signal — turning the perception-only controller from unlearnable to playing, on a general
mechanism that transfers to all 5 games. Biology and the world-model literature both said velocity had to live
here.
