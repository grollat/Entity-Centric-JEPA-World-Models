# Phase 3 — Planning. Rung 1: win-probability value model V(s) + swing δ_t

`V(s_t)` = self-supervised win-probability from the terminal win/loss, on the FROZEN slot-state latent.
`δ_t = V(s_{t+1}) − V(s_t)` = moment-importance signal (also the TD learning signal). **Evaluator, not a
controller** — coupling V into MPC (the `combat_planner.py` scaffold) is the NEXT rung.

Reframe: important = **outcome-belief swing** (sharply moved P(win|history)), NOT "rare". Self-supervised:
the only label is terminal win/loss.

## Steps (do in order; STOP at first failing gate)
- **Step 0** — Markov order: predictor 1-step error vs window w∈{1,2,3,4}, Pong+Combat → pick plateau `k`.
  State window `W_t = (s_{t-k+1..t})`. Dynamics-Markov order = value-Markov order (no separate test).
- **Step 0.5 / GATE 0** — data audit: define terminal `Y` (Pong first-to-N; Combat first-to-N-hits/death);
  report win/loss balance + game-closeness; pre-register the EVAL-ONLY pivotal-event list
  {hit landed, death, lead change, decisive dodge}. ABORT if ~all-wins or few close games (V→constant).
- **Step 1** — value head `V_θ(W_t)=σ(z)`, FROZEN encoder, windowed state.
- **Step 2** — Pong MC: `BCE(V_θ(W_t), sg[Y])` (no bootstrap → collapse-proof floor). Confirm Gates 1–3.
- **Step 3** — Pong TD(0): `y_t = Y if terminal else V_θ̄(W_{t+1})` (θ̄ STOP-GRAD, MANDATORY); BCE; on-policy.
- **Step 4** — Combat raw k-window (failure now = representation, not TD-code).
- **Step 5** — Combat rollout-augmented (info-neutral featurization; the pre-registered occurrent test).

## Gates (pre-committed)
- **Gate 1** — V predicts Y above base rate (AUC + calibration); CLOCK-HARDENED: AUC at matched game-time t,
  sharpening steeper in decisive than close games; V-quality vs k.
- **Gate 2** — not collapsed: std(V) ≫ 0 on a decorrelated sample.
- **Gate 3 (DECISIVE)** — top-|δ| timesteps match the pre-registered pivotal events (precision/recall ±w
  window) ≫ random baseline. Headline Combat result = raw-vs-rollout Gate-3 comparison.

## Invariants (record in report)
stop-gradient ON THE TARGET; loss = BCE; window used consistently both sides of TD; on-policy evaluation.
V = P(win | s, π_data) — policy-dependent. Swing = informativeness, NOT causal necessity (do(¬m) = next rung).

## Out of scope
No segmentation/clustering/hierarchy; no do(¬m) replay; no encoder retrain; no Combat identity fix.
