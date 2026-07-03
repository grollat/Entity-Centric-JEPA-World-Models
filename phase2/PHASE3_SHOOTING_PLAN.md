# Phase-3 Combat — SHOOTING (the actual game): plan + gates

The orientation arc (builds 4–9) was necessary scaffolding, but the BFO scorecard (`combat_bfo.py`) showed the
**game itself — fire, predict-hit, get-shot, predict-threat — is unmodeled**: shells are variable-count and
absent from the state. This is the real Phase-3 demand. Goal of this phase: a **GIF** demonstrating the model
predicting **bullet trajectory, disappearance, and hit/miss for BOTH player and opponent**, and a **simple
world-model MPC planner** that plays the loop: locate opponent → aim → predict hit → fire/hold → predict threat
→ move → repeat.

## Design decisions (forced by the lessons — see [[jepa-methodological-lessons]])
- **Detection = motion ⊕ appearance, fused at the candidate-LOCATION level.** Shell = pure-motion entity (the
  appearance keypoints miss it 25–31%; the motion channel — the same primitive that found the Breakout ball —
  localizes it 98%). Fuse: `C = appearance_kp ∪ motion_blobs`; per-candidate `objectness = max(s_app, s_mot)`;
  radius-NMS dedup. UNTYPED — a mover is anything either channel sees. (No pixel-value constants: motion floor +
  the existing general motion channel, NOT shell=255.)
- **Variable-count slots, UNTYPED.** No "shell slots" (that's game-specific). A slot budget filled by the present
  movers; `present_s` mask gates: learned `e_∅` for empty slots + key-padding mask in attention + residual-output
  ×mask + masked losses. Perm-equivariant predictor tolerates the varying set; identity only matters for the
  effector (which tank is me) and hit OWNER (from spawn-origin), not the scene (swap-cost ≈0).
- **Hit/disappearance is predicted as an EVENT over a ROLLOUT, never a one-shot position-coincidence read.** The
  readout ceiling is ~31px but a hit is a ~6px coincidence → reading exact coincidence through the coarse readout
  fails. Instead a **presence/termination head** `MLP([h_s relational, field(p_s) wall])` predicts per-step
  survival; the hit/miss is read by applying it ALONG a multi-step rollout of every slot (shell ballistic + tanks
  move). This generalizes Breakout's `brick_destroy` occurrent (entity–field despawn = shell×wall = miss) and adds
  entity–entity disappearance (shell×tank = hit). Event-weighted (rare sharp event, like the turn-onset);
  scored sliced to pre-impact frames, vs CV-rollout + a geometric oracle.
- **Planner = world-model MPC (NOT a hand-coded miss-correction).** After a miss (signal: round didn't end), the
  agent SIMULATES candidate near-term action sequences {turn-L→fire, turn-R→fire, move→…} through the world model
  and picks the predicted-hit one; the directional correction EMERGES from the counterfactual rollouts. Needs only
  RELATIVE ranking of candidates (a lower bar than absolute hit-timing → rides over the precision ceiling). This is
  what the orientation head enables: a candidate turn changes the predicted heading → changes the counterfactual
  shell's fate. Closed-loop / receding-horizon. Sidesteps the Breakout-g3b open-loop aiming precision negative.
  AlphaGo/MuZero extension (learned policy/value amortizes the search) is the optional strong-agent follow-on.

## Gates (each cheap, pre-registered, gates the next)
- **Gate 0 — DATA (DONE, PASS).** Engaged dual-aim policy + aggressive-duel data config (opp_fire_cone=0.25,
  fire_every=18; canonical game untouched). 100 eps: player 42 hit / 884 miss, opp 12 hit / 201 miss, shells 37%
  of frames. Representative. Use ~400–500 eps for training positives. Decorrelated variant retained for the
  separation gate. `combat_shells.py stats`.
- **Gate 1 — DETECTION (fused seed).** Wire the general motion channel into the seed (union + max-objectness +
  dedup). PASS: all movers (tanks+shells) localized >90% on engaged data, value-free, and **no-regression**
  (Pong/Breakout seed unchanged). [motion gave 98% standalone; build the fusion.]
- **Gate 2 — VARIABLE-COUNT BINDING.** presence-mask + masked attention + `e_∅` + the existing tracker spawn/kill;
  retrain. PASS: phase-1 **bit-identical** when all-present; shells bound (decode above base, judged honestly);
  empty slots provably inert.
- **Gate 3 — ROLLOUT + DISAPPEARANCE (linchpin).** *3a* roll all slots H steps stably (positions ≥ CV). *3b*
  presence head predicts disappearance ALONG the rollout (frame + type: wall=miss vs tank=hit), event-weighted,
  sliced, vs base/CV.
- **Gate 4 — HIT/MISS, both owners, over rollouts.** `my_hit` = counterfactual self-shell spawn → roll → predicted
  shell+enemy co-disappearance. `opp_hit` = observed enemy shell → roll → predicted self-disappearance. AP ≫ base
  AND ≥ geometric oracle, sliced. Bar for the planner = RELATIVE ranking of counterfactual actions.
- **Gate 5 — MPC PLANNER (phase deliverable).** Simulate candidate action-rollouts, pick best predicted outcome,
  receding horizon. Metric = win-rate / shots-to-hit vs a reactive baseline. Tolerates an imperfect predictor.
- **GIF.** At a decision frame: the model imagining 2–4 candidate action-rollouts (ghost shell trajectories +
  predicted hit/miss each), the agent selecting the predicted-hit action, then the real outcome — for player AND
  opponent shells. The canonical model-based-planning shot.

## Game-general certification
Model/training additions ALL general: motion⊕appearance fusion (magno/parvo); variable-count slots (set-transformer
padding, untyped); presence head (brick-destroy generalized); field-queried despawn (Breakout occupancy coupling);
relational hit (bounce interaction). Game-specific ONLY in: the data policy, the planner (application/consumer),
and the probes (eval-only) — the sanctioned exceptions. Space-Invaders test holds: same model would handle alien
bullets + alien deaths unchanged.

## Risks (honest)
1. **Readout ceiling (31px) vs hit precision (6px)** — most likely to cap Gate 4. Hope: the presence head reads
   the relational latent (relative proximity), not absolute decoded px. If it can't get timing → points back to the
   slot-precision frontier, found honestly.
2. **Identity through crossings** — perm-equivariance protects the scene; effector/owner attribution is the residual.
3. **Hits are rare** — needs enough episodes for positives (both owners).

## Linchpin
Gate 3a (stable multi-step rollout of shell+tanks) + counterfactual action-conditioning. If a shell rolls cleanly
and a *turn* changes its rolled fate, the MPC planner and the GIF follow even with soft absolute precision.
