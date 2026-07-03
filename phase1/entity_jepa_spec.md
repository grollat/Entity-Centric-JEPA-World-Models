# Entity-Centric JEPA World Model — Spec (Final)

> A self-supervised world model whose latent is a **set of learned entity slots**, each
> with a time-series of states, with **attention-based relational dynamics**, that learns to
> play by **watching then practicing** — and is built to be far more **sample-efficient**
> than a pixel-prediction baseline. Breakout is the minimal instantiation (~4 entities,
> 1 effector); a robot is the same architecture scaled (Appendix B).

**Build philosophy.** One architecture (entity-centric) from the start, run with *few*
entities so results generalize. Build in phases; each has an objective, a measurable
*gate*, and artifacts to send back for re-evaluation. Pass a gate, report, continue.
Learning to play is two stages — **watch** (self-supervised, from real gameplay) then
**practice** (RL by playing) — mirroring how people learn. Sections 1–4 are the design and
the "why"; 5–10 are execution; appendices cover theory and scaling.

---

## 1. Vision & first principles

### 1.1 What we are building
A **world model**: given the current world state and an action, predict the next state.
With it you can *plan or learn a policy* instead of discovering behavior by blind trial.
The standard generative approach (predict every pixel) is data- and compute-hungry because
most of that effort is spent on irrelevant appearance. We make three different commitments.

### 1.2 The three commitments (and why)
- **(a) Predict in latent space, not pixels (JEPA).** Predict the next *embedding*, not the
  next image. Capacity goes to the world's true degrees of freedom, not surface texture →
  sample- and compute-efficiency. (LeCun 2022; I-JEPA, Assran et al. 2023.)
- **(b) Structure the latent as a set of entities.** The world is compositional — objects
  with their own states that *interact*. The latent is a **set** `{e_1..e_K}`, one small
  vector per entity. Payoffs: generalization across object count, explicit relational
  reasoning, and the right inductive bias for robotics. (Slot Attention, Locatello 2020;
  C-SWM, Kipf 2020.)
- **(c) Self-supervised, with explicit anti-collapse.** No labels: predict the next latent
  from the current one + action, target = the real next frame. The central danger is
  **collapse** (encoder → constant). Prevent it explicitly with VICReg, later optionally
  SIGReg. (Bardes 2021; LeJEPA, Balestriero & LeCun.)

### 1.3 The correctness lens: identifiability
We judge "did it recover the real structure" by **identifiability up to the problem's
symmetries**: for entities, that is **slot permutation × per-slot rotation** (which object
is "slot 1" is arbitrary; each slot's axes are free up to rotation). Two objective tests,
used as gates:
1. **Linear-probe test** — a *linear* map from a slot recovers the true entity state, and is
   nearly as good as a nonlinear probe (small gap ⇒ linearly identifiable; large gap ⇒
   entangled).
2. **Slot-binding test** — each physical object consistently occupies one slot over time.

### 1.4 Why temporal structure is required
Recovering factors from static images alone is impossible (nonlinear-ICA impossibility,
Hyvärinen & Pajunen 1999; Locatello 2019). Temporal pairs `(frame_t, frame_{t+1})` + the
action supply the structure that makes identification possible — which is why this is a
*world* model trained on sequences.

### 1.5 Learning to play: watch, then practice
- **Watch:** self-supervised dynamics learning on *real* gameplay (predict next slots),
  plus an optional **behavior prior** (predict the player's action = imitation). No reward
  needed yet.
- **Practice:** the agent acts, gets real reward, and refines — starting from the watched
  prior instead of random flailing. The practice phase also *repairs the coverage gap* of
  expert watching (experts rarely visit "about to lose" states; practice visits them).
This is the VPT / AlphaGo recipe (watch to bootstrap, practice to master) and the
sample-efficiency win over RL-from-scratch.

### 1.6 From Breakout to robots
General model: a set of entities, some **effectors** (carrying actions); attention dynamics;
goals as target entity configurations; a learned policy (amortized) for real-time control.
Breakout is K≈4, single-effector. A robot is the same, scaled (Appendix B).

---

## 2. Architecture (converged)

```
  4 frames        CNN           BINDER (learned,            relational predictor
 (B,4,84,84) ──► feature ──►  capacity-capped slots) ──►  self-attn over slots
                 map           set {e_1..e_K} (B,K,d)       + per-slot MLP, ×L
                                      ▲                        │  (action(s) attached
                              entities appear HERE             │   to effector slot)
                              (not from the CNN)               ▼
                                                       predicted next slots
                                                          {ê_1..ê_K} (a SET)
  train (watch):  align ê_{t+1} to stop-grad binder(frame_{t+1}); + VICReg per slot
                  (+ optional: predict player's action = behavior prior)
  practice:       policy(slots) acts in game → real reward → refine
```

**Key properties and the reason for each**

- **The CNN does not output entities — the *binder* does.** CNN → feature map; the binder
  (Slot Attention or DETR-style object queries) turns features into a *set of slots*. Reason:
  entities are an emergent decomposition, not a fixed read-off.
- **The latent is a *set*, not one vector.** There is no single vector encoding the whole
  scene; each slot encodes one entity. Reason: this is what generalizes — per-entity state
  in its own slot, count carried by the number of slots.
- **Slots are learned, with a *capacity-capped, flexible count*.** Slot *content* is emergent
  (never hand-assigned). K is an upper bound; unused slots stay empty/inactive, so the
  effective count is learned. Reason: "use as many as needed" without solving open-K
  inference. Run *few* (K ≈ 4–6) so results generalize and compute stays cheap.
- **Effectors are entities; actions attach to their slots.** Multiple simultaneous actions =
  multiple effector slots receiving inputs; coordination emerges via attention; adding an
  actuator = adding a slot. (Breakout: one action on the paddle slot.)
- **Dynamics = attention over slots, recomputed each step.** A *time-varying* interaction
  graph (ball interacts with brick A now, B later). The relational self-attention *is* the
  predictor (attention + per-slot MLP, stacked), not a separate stage.
- **Bricks are a first-class entity.** Make the brick wall a (grid-structured) slot so
  ball↔brick is a *learned interaction* that both reflects the ball and removes the brick —
  exactly what the relational update represents. Boundary walls: either explicit seeded
  slots or implicit "near edge → reflect" baked into the ball-slot update (they're static,
  so implicit is often simpler).
- **Everything in latent space; no pixel decoder.** The JEPA efficiency thesis.

**Dimensions.** Per-slot dim `d_slot` is *small* (set by one entity's complexity, ~16–64),
*independent of entity count*. `K` is the capacity cap (~4–6). Total capacity = `K·d_slot`.
This is the decoupling the flat model lacked: per-entity dim vs entity count are separate
knobs.

---

## 3. Modules (role · mechanism · choice · interface · gotchas)

Conventions: `B` batch, `K` slots (cap), `d` = `d_slot`, `L` predictor layers, `N_in`
encoder feature locations.

### 3.1 Preprocessing
ALE → `AtariPreprocessing`(grayscale, 84×84, scaled) → `FrameStackObservation(4)` ⇒
`(B,4,84,84)`. Stack-of-4 makes velocity observable (motion = differences across channels).
Gotcha: base env `frameskip=1`.

### 3.2 CNN feature extractor
Nature-DQN conv stack → a feature map `(B, C, H', W')`. **Not** the entity producer — it
provides the features the binder consumes. CNN is chosen for spatial locality, translation
equivariance (one "ball detector" fires anywhere), parameter efficiency, and sample
efficiency from scratch (vs data-hungry ViT).

### 3.3 Binder (learned slots)
`(B,C,H',W') -> (B,K,d)`. Two viable mechanisms:
- **Slot Attention** (Locatello 2020): K learnable query slots iteratively compete over
  feature cells; over-slot softmax creates competition so slots specialize.
- **DETR-style object queries:** N learnable queries cross-attend to features, each emits an
  entity or "no object" — most directly gives a learned, flexible count.
Capacity cap K + empty-slot allowance ⇒ effective count is learned. Gotchas: temporal
consistency (same object → same slot across frames) is the fiddly part — adopt SAVi (Kipf
2021) ideas if slots swap identity; static objects (boundary walls) may not get a slot from
vision alone (seed them or handle implicitly).

### 3.4 Action / effector binding
Action embedding (`nn.Embedding` discrete / MLP continuous) attached to the **effector
slot** before the predictor. Multiple effectors ⇒ a list of actions, one per effector slot.
Breakout binding (action→paddle slot) is *given*; for robots it can be given or learned
(harder).

### 3.5 Relational dynamics predictor
`(slots, actions) -> next slots`. L layers of [multi-head self-attention over slots
(interactions) + shared per-slot MLP update + residual]. Expose attention `(B,heads,K,K)`.
This *is* the predictor (SlotFormer recipe, Wu 2022; ancestors: Interaction Networks/Graph
Networks, Battaglia 2016/2018; NRI, Kipf 2018; GAT, Veličković 2018). Sparsity knob (later,
for scale): softmax → top-k/entmax or RIMs-style routing (non-differentiable → Gumbel/ST).

### 3.6 Loss
- **Alignment:** `MSE(pred_slots, stopgrad(binder(next_obs)_slots))` — stop-grad on target
  (half of collapse prevention).
- **VICReg variance (anti-collapse):** per-dim hinge `mean_j relu(γ − std_j)` over the batch
  (flatten to `(B·K,d)`); forces each dim's std ≥ γ.
- **VICReg covariance:** off-diagonal of `C=(1/(B−1))Σ(z−z̄)(z−z̄)ᵀ`, squared, summed /d.
- **Total:** `25·align + 25·var + 1·cov`, `γ=1`. Upgrade path: swap VICReg → SIGReg to
  match the isotropic-Gaussian identifiability theory.

### 3.7 Probe (evaluation only — never in training)
Freeze the model; per-slot fit a **linear** map slot → true entity state (ball x,y; paddle
x); compare to an MLP probe. Small gap ⇒ linear identifiability. Ground truth from any
swappable source: **RAM/AtariARI** (Anand 2019, Atari only, easiest), **computer vision**
(blob/grid detection on frames — keeps it "video only"), or **simulator poses** (robotics).
Training needs *no* labels; this is just the measuring stick.

### 3.8 Learning to play (lean, not prescriptive)
- **Watch:** the §3.6 self-supervised loss learns dynamics; optionally add a head predicting
  the player's action (behavior prior / imitation). Needs actions in the data — logged, or
  inferred via a small inverse-dynamics model (VPT trick) if only video.
- **Practice:** a policy MLP on slots acts in the real game; reward = discounted return
  (terminal win/lose) + optional dense shaping (score). Refine from the watched prior. Start
  lean (policy-gradient from returns); a value head (critic) is *optional* and, if used,
  learns from any experience — it does **not** need expert data.
- **Optional model check:** before/instead of a policy, you can validate the world model is
  *plannable* with short-horizon CEM/MPC (PlaNet/Dreamer-style). The deployed controller is
  the learned policy (amortized — see Appendix B for why this matters at scale).

---

## 4. Prior art we build on

| Work | What it is | What we take |
|---|---|---|
| JEPA / *A Path Towards AMI* (LeCun 2022) | The architecture concept | Predict in latent, not pixels |
| I-JEPA (Assran 2023) | First image JEPA | Joint-embedding latent prediction |
| LeJEPA / SIGReg (Balestriero & LeCun) | JEPA + isotropic-Gaussian reg, identifiability theory | Collapse upgrade + correctness lens |
| VICReg (Bardes 2021) | Variance-Invariance-Covariance reg | Default, transparent anti-collapse loss |
| Slot Attention (Locatello 2020) | Competing learned slots | The object binder |
| DETR (Carion 2020) | Learned object queries | Flexible-count binder alternative |
| SAVi (Kipf 2021) | Slot attention through video | Temporal slot consistency |
| C-SWM (Kipf 2020) | Object slots + relational transition, no reconstruction | Closest prior instantiation — read first |
| SlotFormer (Wu 2022) | Transformer dynamics over slots | The relational predictor |
| NRI / GAT / Interaction&Graph Nets (Kipf 2018; Veličković 2018; Battaglia 2016/2018) | Relational/graph dynamics | Foundations + sparse relations |
| Dreamer V1–V3 (Hafner 2019–2023) | Learn + play through a latent world model | Imagination-based policy learning; categorical latents option |
| PlaNet (Hafner 2019) | Latent CEM planning | Optional model-plannability check |
| VPT (Baker 2022) | Watch unlabeled video → IDM → BC → RL | The watch-then-practice recipe; action inference |
| World Models (Ha & Schmidhuber 2018) | Latent dynamics + controller on a game | The template |
| AtariARI (Anand 2019) | Annotated Atari RAM | Probe ground truth |
| Gymnasium + ALE (Farama; Bellemare 2013) | The environment | Breakout, actions, RAM |

---

## 5. Build phases (gate · report · likely failures)

### Phase 0 — Env & data
Collect **real gameplay with logged actions** (human, scripted, or a trained agent); include
some exploratory/random transitions for dynamics coverage (practice repairs the rest). If
only video is available, plan an inverse-dynamics model to infer actions.
- **Gate:** transitions load `(4,84,84)`; actions present; coverage spans varied states.
- **Report:** # transitions, action histogram, sample stacked frames, source of play.

### Phase 1 — Entity world model, no collapse (read the collapse metric first)
Build the full pipeline (CNN → binder → slots → relational predictor) at small K (4–6).
Don't add a flat stage; isolate failures by *which diagnostic you read first*.
- **Gate:** `emb_std` stabilizes near γ (~0.5–1.5), does not crash to 0; `align` decreasing.
- **Report:** total/align/var/cov + `emb_std` vs steps.
- **Failures:** `emb_std→0` → ↑`λ_var`, verify stop-grad on target only.

### Phase 2 — Slot binding quality
Now check the *binding* diagnostic on the same model.
- **Gate:** paddle / ball / brick-wall each consistently dominate a distinct slot across
  frames; appropriate slots active, others empty.
- **Report:** per-slot saliency/attention viz; slot→entity assignment; frame-to-frame
  consistency.
- **Failures:** identity swaps → SAVi consistency, slot init/iters; static wall unbound →
  seed a slot or handle reflection implicitly.

### Phase 3 — Linear-identifiability probe (per slot)
- **Gate:** linear-probe R² > ~0.85 for ball/paddle **and** small linear-vs-MLP gap.
- **Report:** linear & MLP R²/MSE and the gap, per relevant slot.
- **Failures:** large gap = entangled → more data, ↑`λ_cov`; both poor → revisit Phase 1.

### Phase 4 — Relational dynamics & bounces
Predict next slots with the attention dynamics; bricks as an entity so ball↔brick reflects +
removes.
- **Gate:** interpretable, event-aligned attention (ball-slot attends to wall/brick at
  contact); predicted trajectory bends at walls; brick removal predicted.
- **Report:** attention maps over time near contacts; prediction error.
- **Failures:** diffuse attention → entropy penalty; bounce missed → check brick-entity /
  boundary handling.

### Phase 5 — Multi-step prediction through bounces
Roll forward k=1..10 (direct or recursive — note which); evaluate through bounce events.
- **Gate:** 1-step cosine > ~0.9; graceful degradation; bounces qualitatively correct.
- **Report:** error & cosine vs horizon; a rendered predicted-vs-actual rollout.
- **Failures:** smear at exact contact (expected) → shorter horizon + recursive reflection,
  or a multimodal head.

### Phase 6 — Action / effector factoring
- **Gate:** counterfactual correctness — different actions ⇒ correctly different predicted
  paddle/ball.
- **Report:** action-conditioned 1-step accuracy; counterfactual rollout comparison.
- **Failures:** action ignored → check injection point / embedding scale.

### Phase 7 — Watch: behavior prior (optional)
Train a policy MLP on slots to predict the player's action (behavioral cloning) from real
games.
- **Gate:** policy matches held-out actions above chance and plays non-trivially unaided.
- **Report:** action-match accuracy; a sample episode under the prior.

### Phase 8 — Practice: RL fine-tuning
Policy acts in the real game; reward = discounted return + optional score shaping; refine
from the watched prior. Lean policy-gradient first; critic optional.
- **Gate:** practice clearly improves over the watched prior and beats random; ideally clears
  bricks.
- **Report:** return / bricks vs the prior and vs random; learning curve.
- **Failures:** instability → start from a stronger prior; reward exploiting model error (if
  using imagination) → validate model first / shorten imagined horizon.

### Phase 9 — Sample-efficiency thesis (headline)
Matched baseline: *same* encoder/binder, but predictor reconstructs the next *frame* (pixel
space). Sweep N = {1,2,5,10,20,50} games. **Only the prediction target differs.**
- **Gate:** the entity/JEPA model reaches the competence threshold at smaller N, with
  held-out prediction-error-vs-N curves explaining why.
- **Report:** competence vs N and held-out k-step error vs N, for both.

---

## 6. Tech stack & repo
- Python 3.11+, **PyTorch** (readable/debuggable for a from-scratch learning project).
- GPU: CUDA → else **MPS** (Apple Silicon) → else CPU. On Mac:
  `PYTORCH_ENABLE_MPS_FALLBACK=1`, keep tensors **float32** (no float64 on MPS); env runs on
  CPU regardless.
- Env: Gymnasium + `ale-py` + AutoROM (`AutoROM --accept-license`).
- Probes/metrics: scikit-learn, matplotlib, optional W&B/TensorBoard.
- Layout: `data.py` · `models.py` (cnn, binder, predictor, losses, heads) · `train.py`
  (watch loop + diagnostics) · `probe.py` · `play.py` (practice/RL, optional CEM check) ·
  `eval.py` (Phase 9) · `viz.py` · `configs/`. Seed env/numpy/torch; log configs.

## 7. Hyperparameters
| Knob | Default | Controls |
|---|---|---|
| `d_slot` | 32 | Capacity per entity (small, count-independent) |
| `K` (cap) | 4–6 | Max entities; empties allowed |
| `slot_iters` | 3 | Binder iterations; ↑ if binding unstable |
| `heads`, `L` | 4, 2 | Relational dynamics capacity |
| `batch` | 256 | Throughput/memory |
| `lr` | 3e-4 | Adam |
| `H` (rollout/plan) | 5–10 | Multi-step / practice horizon |
| `λ_inv,λ_var,λ_cov` | 25,25,1 | Loss weights (↑`λ_var` if collapsing) |
| `γ` (std target) | 1.0 | Anti-collapse threshold |
| `discount` | 0.99 | RL return discount (practice) |
| frame stack | 4 | Velocity observability |

## 8. Open design decisions
- Binder: Slot Attention vs DETR queries (latter = cleaner learned count).
- Boundary walls: explicit seeded slot vs implicit reflection in ball dynamics.
- Multi-step head: direct (no compounding, smears at events) vs recursive (compounds, shares
  params) vs short-rollout-trained hybrid.
- Practice: policy-gradient-from-returns (lean) vs actor-critic vs imagination (Dreamer).
- Collapse reg: VICReg (default) → SIGReg (theory-aligned).
- Action source when watching: logged vs IDM-inferred.

## 9. Failure modes & diagnostics
| Symptom | Phase | Cause | Fix |
|---|---|---|---|
| `emb_std→0` | 1 | Collapse | ↑`λ_var`; stop-grad target only |
| MLP probe ≫ linear | 3 | Entangled latent | more data; ↑`λ_cov` |
| Slots swap identity | 2 | No temporal consistency | SAVi; slot init/iters |
| Slots all alike | 2 | No competition | over-slot norm; ↑iters |
| Static wall unbound | 2/4 | Vision saliency | seed slot or implicit reflection |
| Diffuse attention | 4 | No specialization pressure | attention-entropy penalty |
| Smear at bounce | 5 | Sharp event/multimodality | recursive reflection; multimodal head |
| Action ignored | 6 | Bad injection | check effector-slot injection |
| Practice unstable | 8 | Weak prior / model exploitation | stronger prior; validate model; shorter horizon |

## 10. Re-evaluation protocol (per phase)
1. Phase # + one line. 2. The phase's listed metrics/plots. 3. Pass/fail vs gate with
numbers. 4. Anything surprising/broken (brief). 5. If stuck: minimal snippet + observed vs
expected. One phase per submission so a wrong turn is caught early.

---

## Appendix A — Theory cheat-sheet
- **Linear identifiability** — with isotropic-Gaussian latents + a stationary additive-noise
  transition, the JEPA optimum recovers latents up to an orthogonal `Qz`; a *linear* probe
  then reads any factor. Phase 3 tests this. For entities the residual symmetry is slot
  permutation × per-slot rotation.
- **OU / linear-Gaussian latent** — the only additive-noise transition keeping a standard
  Gaussian stationary is `z'=ρz+√(1−ρ²)η`. That's a linear-Gaussian state-space model:
  Kalman-optimal, multi-step prediction closed-form (`Fⁿ`, no compounding). Learning a latent
  where dynamics are linear-Gaussian is the deeper purpose (cf. E2C).
- **ρ = predictability horizon** — degree-d features decorrelate as ρᵈ; an n-step forecast
  reverts to prior at ρⁿ. ρ (and event density) set how far you can predict; `d` sets
  capacity.
- **Why VICReg prevents collapse** — variance hinge makes the constant solution infeasible;
  covariance term decorrelates. SIGReg achieves the stronger isotropic-Gaussian condition
  the theory assumes.
- **Why temporal pairs** — static-image factor recovery is impossible; consecutive frames +
  actions are the structure that makes it possible.

## Appendix B — Scaling to humanoid (post-Breakout targets)
Audit: most steps are linear in entity count K (encoder, binding FLOPs, VICReg, action
injection — effectors are essentially free). **Two steps scale poorly:** relational
self-attention is O(K²) compute *and memory* (memory breaks first, ~K>10⁴), and online
planning suffers the action-dimension curse + O(K²) per rollout. Fixes, in priority order:
1. **Keep the active working set small.** Thousands of *potential* entities ≠ thousands of
   *active* slots; instantiate slots only for currently-relevant entities (bounded-attention,
   like human object tracking). Turns K² from "thousands²" into "tens²."
2. **Sparse/local attention** via a spatial index (k-NN, hashing): O(K·k). Physical locality
   is a strong prior.
3. **Perceiver-style latent bottleneck:** cross-attend K entities into M≪K summary latents,
   reason on M, scatter back: O(K·M), decoupling compute from entity count.
4. **Hierarchy / scene graph** (parts→objects→groups); the body is already hierarchical.
5. **Amortized policy, not online search.** Distill planning into a policy (Dreamer-style) —
   O(1) per control step, the only way to hit real-time control rates. Plan over **skills**,
   not raw joint torques, to beat the action-dimension curse.
Honest caveat: these make it *computationally* tractable; binding thousands of entities,
contact-rich discontinuous dynamics, real-time, and sim-to-real remain open research
problems, not config changes. Breakout (K≈4) is firmly in the cheap regime — the right place
to validate the *ideas* before the scaling problems bite.
