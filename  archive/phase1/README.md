# Hypertrail World Model — Entity-Centric JEPA on Breakout

A self-supervised **world model** whose latent is a *set of learned entity slots*
with attention-based relational dynamics, learned by **watching then practicing**.
Breakout is the minimal instantiation (~4 entities, 1 effector). Two specs drive
this repo: `entity_jepa_spec.md` (the model) and `breakout_sim_spec.md` (the data
engine). The headline thesis: this is far more **sample-efficient** than a
pixel-prediction baseline.

## Why a custom simulator (not ALE)
The sim knows every entity's exact state, so probe labels and slot-binding
evaluation are *exact* — no RAM scraping or CV. It's deterministic (store
`seed + action-trace`, regenerate frames losslessly → tiny datasets) and the
brick grid is configurable (the entity-count generalization knob).

**The one hard rule:** the model's observation is **pixels only**. True symbolic
state lives in `info` for evaluation/reward/debug and is *never* fed to the model.

## Layout
```
breakout_sim/        the deterministic data engine + RL env
  core.py            BreakoutCore — pure numpy physics (source of truth)
  render.py          Renderer — state -> RGB/gray frame at any resolution
  env.py             BreakoutEnv — Gymnasium wrapper: obs=pixels, info=true state
  policies.py        RandomPolicy (coverage) + TrackingPolicy (scripted expert)
  record.py          EpisodeRecord + replay() + verify_replay() (determinism gate)
  run.py             bulk reproducible episode generation
  viz.py             filmstrip PNG of an episode
jepa/                the Entity-Centric JEPA world model
  models.py          CNN -> SlotAttention binder -> RelationalPredictor + VICReg
  data.py            streaming loader (replays records -> frame stacks lazily)
  train.py           watch loop + collapse diagnostics (Phase 1 gate)
  probe.py           linear-identifiability probe (Phase 3)
tests/test_sim.py    physics + determinism acceptance tests (13, all pass)
data/records*/       tiny seed+action records (frames regenerate on demand)
```

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy torch gymnasium pygame matplotlib scikit-learn

# 1. sim acceptance tests (no gym needed for the core ones)
python tests/test_sim.py

# 2. generate data (tiny records; frames regenerate on replay)
python -m breakout_sim.run --episodes 30 --policy tracking --records-dir data/records
python -m breakout_sim.run --episodes 20 --policy random  --records-dir data/records_rand
python -m breakout_sim.viz                      # sample filmstrip -> data/sample_strip.png

# 3. watch-train the entity world model (MPS/CUDA/CPU auto)
python -m jepa.train --smoke                    # validate model core, no data
python -m jepa.train --records "data/records,data/records_rand" --limit 20 --steps 5000

# 4. probe linear identifiability of the slots (eval only)
python -m jepa.probe --ckpt jepa/entity_jepa_combined.pt --records "data/records,data/records_rand"
```

## Data provenance
There is **no external dataset** — the simulator manufactures it. Records store
only `seed + config + action-trace`; the loader replays them to regenerate the
84×84 frame stacks on the fly. Two policies generate play:
- **TrackingPolicy** — scripted heuristic that follows the ball (competent
  "expert-ish" demonstrations; clean dynamics).
- **RandomPolicy** — uniform actions (broad coverage incl. about-to-lose states
  the expert never visits).
The model trains on **pixels** from this play; true state is held aside for probes.

## Status (against the spec phases)
**Simulator (breakout_sim_spec):** Phases 0–5 done — deterministic core, renderer,
Gym env, recorder/replay (bitwise-identical gate), agent runner. 13/13 tests pass.

**Entity-JEPA (entity_jepa_spec):**
- Phase 0 (env & data) ✅ — transitions load `(4,84,84)`, actions present, varied states.
- Phase 1 (no collapse) ✅ — `emb_std` ≈ 1.0 (γ=1), stable across all objectives.
- Phase 3 (linear identifiability of STATE) ✅ — with a training-only spatial-broadcast
  decoder (motion-weighted recon of the strided 4-stack + grounded prediction):
  - **Position** — linearly readable from the slot set: **0.87 linR² / 0.96 mlpR²**
    (was 0.43). 
  - **Velocity** — NOT a single-timestep quantity. From one frozen slot ~0.15; from the
    slot's **temporal change** (two consecutive slot-sets) **0.48 mlpR², matching the
    CNN's ceiling (0.46)**. The binder loses no velocity; it lives in the slot dynamics,
    which is how the predictor consumes it. `jepa.diagnose` §3 reports this.
- Phase 2 (object-centric slot binding) ❌ NOT solved — `jepa.viz_slots` shows the slots
  learned a **spatial tiling** (slot0=left strip … slot4=right strip), not entities. No
  slot owns the ball/paddle/wall, and the reconstruction is blurry. Position is decodable
  *because a spatial partition still encodes "which strip + where" = position* — so Phase 3
  identifiability holds **without** true object binding. The two are distinct; the masks
  prove the slots are regions, not objects. This is the spec's known hard part (§9 "slots
  all alike" / spatial partition). Candidate fixes not yet tried: SAVi temporal slot
  consistency (track the ball across regions over time), fewer/narrower slots, lower
  per-slot decoder capacity, attention-entropy penalty, or an object-centric prior.
- Key lessons from the investigation (see git/specs):
  1. **VICReg blocks spatial collapse, not temporal** — a self-target k-step latent loss
     is satisfied by a time-constant latent, so it *amplifies* temporal laziness. Ground
     the temporal pressure in pixels (decoded prediction) instead.
  2. **Motion weighting must be strong** — the ball is ~0.35% of pixels; at motion_weight
     20 it was 4.9% of the recon loss (ineffective). ~500 puts it at ~55%.
  3. **Frame stride** (default 4) so the stack spans real motion (~1.3px/frame at stride 1
     is too marginal for the ~2px ball).
  4. **Probe velocity from slot dynamics, not a single slot** — position is reconstructive
     (per-slot), velocity is predictive (temporal-difference).
- Phase 4/5 (relational dynamics / rollout) ⚠️ blocked on latent validity — the
  bounce-rollout test (`jepa.rollout`) found the predictor's latent **drifts off the
  binder manifold and compounds** (rel-MSE vs binder-future: k1 0.37 → k5 3.75). Root
  cause: `lam_inv=0` (we dropped the self-target to kill the laziness), so the predictor
  was trained only in *pixel* space (decoded prediction) and never to keep its latent on
  the encoder manifold. Consequence: **this model can't be rolled or planned in latent
  space** — the JEPA value proposition. Fix before re-testing dynamics: a latent target
  that is on-manifold *without* the laziness — **EMA/stop-grad target encoder**
  (BYOL/SAVi-style), not the collapsible self-target.
- Phases 6–9 — after binding + latent validity: action/effector factoring, behavior
  prior, RL practice, sample-efficiency sweep.

### Methodological lessons (carry forward)
1. **Judge object binding by the masks, never by position decodability** — a spatial
   partition decodes position for free, so a high position probe is *not* evidence of
   objecthood. `jepa.viz_slots` is the arbiter.
2. **Velocity is a temporal quantity** — probe it from slot *dynamics* (two timesteps),
   not a single static slot.
3. **VICReg blocks spatial collapse, not temporal** — a self-target k-step latent loss is
   satisfied by a time-constant latent and *amplifies* laziness. Ground temporal pressure
   in pixels, or use an EMA target — but a pure decoded-pixel objective then leaves the
   latent off-manifold (the rollout finding). The likely right answer is an **EMA latent
   target** (on-manifold AND non-lazy).
4. **Motion weighting must be strong** (ball ≈0.35% of pixels; weight ~500 ⇒ ~55% of recon
   loss) and the **stack must be strided** (so it spans real motion).
5. **Decouple the two hard problems** — (a) does the entity-centric world model work given
   slots, and (b) can binding emerge unsupervised. Validate (a) now via **conditional slot
   init from the sim's true positions** (a training-only scaffold, like the decoder);
   keep (b) — SAVi temporal consistency + a **flow** target — as a scoped open problem.

### Recommended next sequence
1. **EMA/stop-grad latent target** so latent rollout is valid → re-run `jepa.rollout`
   (does the trajectory bend at bounces, beat constant-velocity?).
2. **Conditional slot init** from sim true positions → validate relational dynamics,
   bounce-as-interaction, multi-step, count-generalization end-to-end with binding scaffolded.
3. **Unsupervised binding** (SAVi temporal consistency + flow target) as the separable
   research thrust, scaffold removed.

### Best checkpoint
`jepa/entity_jepa_pred.pt` — recon (motion×500, stride 2) + grounded prediction
(horizon 3), 2500 steps. Reproduce:
```bash
python -m jepa.train --recon --records "data/records,data/records_rand" --limit 20 \
    --steps 2500 --batch 64 --horizon 3 --stride 2 --lam-recon 50 --lam-pred 50 \
    --motion-weight 500 --save jepa/entity_jepa_pred.pt
python -m jepa.diagnose --ckpt jepa/entity_jepa_pred.pt --records "data/records,data/records_rand"
```

## Key design choices (spec §8 open decisions)
- **Binder:** Slot Attention with *learned* initial slots (per index) → temporal
  slot-identity consistency, so predicted slot k aligns to target slot k without
  Hungarian matching.
- **Action injection:** action embedding broadcast to all slots; the relational
  attention learns to route it to the paddle slot (cleaner than hand-assigning an
  emergent effector slot).
- **Collapse reg:** VICReg (default); upgrade path to SIGReg.
- **No pixel decoder** — everything in latent space (the JEPA efficiency thesis).
