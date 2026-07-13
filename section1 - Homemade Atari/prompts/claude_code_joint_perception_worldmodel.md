# Claude Code — JOINT (end-to-end) training of perception + world model

**Role split:** this is the spec; you implement + measure. Today perception and the world model are trained
**separately**: the proposer is trained by transport-reconstruction (`model/perceptor/train.py` → `proposer_unified.pt`),
and the world model is trained by the JEPA prediction loss (`model/world_model/world_model.py`) on **detached** seed
positions (the proposer runs in data-gen, positions stored as NumPy). The optimizer only touches the world model, so
the prediction error never reaches perception. Hypothesis (grollat): the 5-game plateau is this **decoupling** — the
proposer optimizes *reconstruction*, not *prediction*, so its seed is precision/usefulness-misaligned with what the
world model needs, and the measured self-supervised BFO cost (dynamics 3–7×, agency collapse) is the symptom.

**Goal:** close the one break so the prediction error backpropagates through the binder into the proposer — perception
learns *where the world model needs it to look* — and measure whether that beats the separate-training ceiling.

## The single change (close the break)
- **Run the proposer IN-GRAPH inside the world-model training step** (not `no_grad`, not offline). On each batch's M1
  frames, the proposer emits its spatial-softmax keypoints as **live tensors**.
- **Feed the live positions to `bind_cond`** — the read is already differentiable (`grid_sample(mode="bilinear",
  align_corners=True)`), so ∂(prediction loss)/∂position flows into the proposer's heatmaps and conv trunk.
- **One optimizer over both networks** (world model `m.parameters()` + proposer parameters). Warm-start from the
  current `proposer_unified.pt` + the separate world-model checkpoint; a lower LR for the proposer (fine-tune).

## Guardrails (non-negotiable — from the project's own findings)
- **Scope by loop-corrigibility.** Backprop prediction only into the proposer's **where** (positions) / **what**
  (features) / **presence** — those are corrigible. The role→slot **assignment stays FEEDFORWARD**: keep the existing
  channel-stable pinning (`perceptor/seed.py` `_effector_channel` argmax-R², `_mover_channels`), compute the
  assignment **indices with `.detach()`**, then *gather* the live keypoints at those channel indices → differentiable
  slot positions. Do NOT make identity/association differentiable (identity among exchangeables is non-corrigible;
  prediction entrenches swaps).
- **Regularizers — keep the collapse-preventers, soften the task-proxies (the crux).** In separate training the
  proposer's regularizers were hand PROXIES for the downstream signal ("detect the entities / how many / where
  precisely"). Joint training supplies that signal directly, so a strong proxy now actively \emph{fights} the
  prediction gradient. Current code (`model/perceptor/train.py`) = recon (motion-weighted 30×) + coverage
  (evidence-gated, held-out) + anti-collapse (presence-variance) + separation; the dedup / sparsity-ℓ1 /
  spurious-presence terms were already **REMOVED (2026-07-09)** because they destabilised training — leave them out,
  duplicates are accepted and the world model down-weights them.
  - **KEEP strong (collapse-preventers):** the transport-recon anchor + the anti-collapse (presence-variance) term +
    a presence floor. Joint training makes collapse *more* likely (a degenerate detector is trivially predictable),
    so these are load-bearing: `L = L_predict + λ_rec·L_recon + λ_ac·anti-collapse + presence-floor`.
  - **SOFTEN / sweep down (task-proxies):** the recon **motion-weight** (30× → sweep toward ≈uniform; prediction
    supplies "focus on movers," and a hard weight biases perception away from predictively-relevant \emph{static}
    structure — a wall the ball bounces off, a static threat); **coverage** (especially its hand-tuned chroma
    evidence-gate — prediction supplies "which entities"); and **separation** (it forces keypoints onto background,
    the diagnosed pong/breakout spurious bug). Demote each to a weak floor and let prediction decide which/where/how
    precise. Do NOT re-introduce the removed dedup.
- **Train the softmax you deploy (REVERSE the train/infer split).** `proposer.forward` trains on the GLOBAL softmax
  while `detect` deploys the LOCAL windowed `local_spatial_softmax` — so the prediction gradient would sharpen a
  position the deployment never uses. For the joint fine-tune, use `local_spatial_softmax` at **training** too (you
  warm-start, so no long-range migration is needed), so prediction directly sharpens the deployed sub-pixel read.
- **Shield the appearance embedding.** Identity is non-corrigible: keep `e_head` trained feedforward
  (recon/contrastive) only and **block the prediction gradient into it** — prediction must never reshape identity.
- **No oracle.** `g.info()` only in the eval-only BFO scorer. **No hand constants** (λ_rec, λ_ac, motion-weight, LRs
  swept/measured).
- **Re-run the all-5 non-reg** after any shipped change.

## Gated experiment — cheapest-first, this is a real ceiling test.

### S0 — make the path differentiable + apply the regularizer changes + verify no collapse.
Implement together: **(i)** proposer in-graph → live positions → binder (the differentiable path); **(ii)** switch
`proposer.forward` to `local_spatial_softmax` so training matches deployment; **(iii)** block the prediction gradient
into `e_head` (detach before anything identity-related); **(iv)** demote the task-proxies — motion-weight 30×→sweep,
coverage-gate, separation — to weak floors, keep recon + anti-collapse + presence-floor strong. Run a few hundred
steps on one game.
**Collapse diagnostics (report all):** proposer detection recall vs eval-only groundtruth (must not fall), slot-std
(healthy, not →0), mean presence + floor holding, recon-anchor loss bounded, keypoints staying on objects (a GIF).
If it collapses, raise λ_rec / λ_ac or lower the proposer LR before proceeding. *Gate:* stable, no collapse.

### S1 — THE CEILING TEST (one clean game).
Warm-start (separate `proposer_unified.pt` + separate world-model ckpt). Joint-fine-tune on **one** clean game
(Breakout or Pong) for N steps. Score BFO with `world_model_eval` (perceived-seed, eval-only scorer) and compare to
the **separate-training baseline** for that game:
- **junction rollout** (model vs CV @ direction-changes), **effector agency**, **continuant R²**, slot-std.
- also confirm the proposer's **detection recall did not degrade** (perception must not be sacrificed to prediction).
- **Model selection by the downstream BFO** (junction + agency), NOT the current worst-object coverage
  (`train._mover_min` / `_coverage`) — coverage was a proxy for "don't drop an entity"; the objective is now prediction
  quality. (The coverage eval stays as a *diagnostic*, just not the selection criterion.)
*PASS* = joint beats separate on junction + agency (prediction-shaped perception improves the dynamics) with recall
held. *If no gain* → the ceiling is world-model capacity or the seed is not the bottleneck — a real, reportable result.

### S2 — if S1 wins, all five.
Joint-train all 5 (per-game or one shared run), emit the perceived-seed BFO for all 5 vs the separate-seed baseline
(the `SELF_SUPERVISED_BFO` comparison): does joint training **recover toward the oracle-parity** the separate seed
lost? Run the all-5 non-reg.

## Optional deeper version (note, do NOT build unless S1 wins big)
Share **one** conv backbone between the proposer (detection) and the binder-CNN (feature encoding) — currently two
separate convs — fully co-adapted by recon + prediction. Bigger change; the S0–S2 minimal version keeps two backbones
and just adds the position gradient.

## Persist
`JOINT_TRAINING_REPORT.md`: the S0 collapse diagnostics, the S1 separate-vs-joint BFO table (the ceiling test), the
S2 all-5 comparison (if reached), and the λ_rec / LR sweep. Update memory
([[frontend-unification-and-deferred-learned-seed]], [[loop-corrigibility-law]], [[full-architecture-unification]]).
**Honest headline either way:** "joint training breaks the separate-training ceiling (junction/agency up, recall
held)" — the co-adaptation result, the novelty hook — or "joint training does not beat separate → the ceiling is
world-model capacity / not the seed," equally publishable. The reviewer folds the outcome into the architecture doc
(a new *joint training* section) + the paper. Do not tune to force a pass.
