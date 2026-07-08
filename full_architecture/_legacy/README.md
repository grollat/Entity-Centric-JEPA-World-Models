# `full_architecture/` — the ONE canonical implementation

This directory is the single source of truth for the entire entity-centric JEPA stack: **perception → world
model → planner**. Every game (Pong, Breakout, Combat, Space Invaders, Pac-Man) runs the **same code**; the only
per-game differences live in `config.py` — the `(simulator, action set, reward)` and the per-game perception seed.
There are no `si_world.py` / `pac_world.py` forks: if a game needs a capability, it lives here and is inert when
unused (orientation ≈ 0 on lateral games; the occupancy field ≈ empty on black-background games).

See `../FULL_ARCHITECTURE.md` for the anti-fork charter, the module audit, and the running results log.

## The pipeline (data flow)

```
   sim frame (RGB)
     │  softcolor.render_soft
     ▼
   M1 colour opponency        train_proposer._chan  →  [L, RG, BY, magno]   (perception.py / world_model.py)
     │
     ├───────────────► PROPOSER detections           perception.py          (keypoints + presence + appearance e)
     │                    │  (the NO-ORACLE seed: agency effector + salience movers + velocity)
     │                    ▼
     │                 PERCEIVED STATE                perceived_state.py     (the deployed controller's input)
     ▼
   WORLD MODEL  (EntityJEPA)  world_model.py
     • conditional binder over the M1 channels (position-indexed read)
     • M2 orientation read + efference head (action→Δo)
     • W3 field module: per-slot local occupancy + a DENSE 6×6 occupancy grid (bricks/walls/aliens/pellets)
     • relational predictor (dynamics) + variable-count slots (e_∅)
     │
     ▼
   PLANNER  (multi-channel value + horizon-AWR)   phase4/nonreg_allgames.py (reused; MultiChannel/train_value/train_policy)
     • learned reward-decomposition value channels · optimistic AWR policy · orientation-complete state
     │
     ▼
   action
```

## The oracle rule (what "no oracle" means here)

The oracle (`g.info()` — true positions, velocities, sim config) is a **data-generation tool only**. It may appear
in exactly two places, both *before* any learning: (1) choosing the **teacher's actions** during data collection
(so demonstrations are competent, not random), and (2) the **reward label** on each transition (the task signal,
config-permitted). Once an episode is recorded, everything downstream is oracle-free: the value/policy learn from
the **perceived** state, and the deployed agent maps `perceived_state → action` with `g.info()` touched only by the
eval-only `groundtruth()` / `win()` scorer. Random-action data would train the world model fine but leaves the
planner nothing competent to imitate — hence the teacher; the teacher is the data source, never the deployed agent.

## Files

### Configuration
| file | what it does |
|---|---|
| **`config.py`** | The ONLY game-specific code on the model path: `ACTIONS`, `MAXSTEP`, `NS` (slot counts), reward, win criteria, and `role_slots` (the per-game oracle perception SEED used to train the world model — kept per-game per the audit). SI aliens are a FIELD, not slots. |

### World model (train + evaluate)
| file | what it does |
|---|---|
| **`world_model.py`** | The unified EntityJEPA world model. Renders episodes → M1 channels → binds slots (M1 + M2 orientation + W3 occupancy field) → relational predictor → magno-weighted recon + VICReg + efference loss. `train <game>` writes `wm_<game>.pt`. Same code for every game. |
| **`world_model_eval.py`** | The BFO scorecard: continuant decode (position from the bound latent), slot-std (collapse check), rollout-vs-CV (overall + **@junction**, the discriminating dynamics test), effector agency. Gates honestly on dynamics + agency, not just continuant R². Writes `BFO_SCORECARD_<game>.md`. |
| **`retrain_all.py`** | Driver: retrain + BFO-eval all 4 phase games through the one architecture. |

### Perception (the no-oracle front-end)
| file | what it does |
|---|---|
| **`perception.py`** | Loads the per-game trained **Proposer** and runs it on the M1 channels → a discrete set of `(position, presence, appearance)` detections. `detect` (one frame, online) and `detect_batch` (offline data-gen). Perception-only. |
| **`perceived_state.py`** | Builds the controller's PERCEIVED state from proposer detections (no `g.info`): effector by **agency** (action→displacement R², the `EntitySeed` rule), movers by **salience**, velocity by per-channel finite-diff, effector **heading** by an anisotropy-gated M2 barrel read. Same 39-dim vector the oracle `gstate` produced. Offline `states_from_episode` + online `PerceivedState`. |
| **`perceived_seed_probe.py`** | Cheap de-risk: can the proposer's detections localize each game's entities well enough to seed binding? Hungarian-matched to an eval-only groundtruth (scoring only). Writes `PERCEIVED_SEED_PROBE.md`. |

### Controller / non-regression
| file | what it does |
|---|---|
| **`perceived_controller.py`** | **FA.2.5** — the no-oracle, end-to-end, controller-connected non-reg. Reuses the validated multi-channel-value + horizon-AWR code, but the state is PERCEIVED and deployed play picks actions only from `policy(perceived_state)`. Teacher heuristic collects data; `g.info` only in the eval-only scorer. Writes `NONREG_PERCEIVED.md`. |
| **`nonreg.py`** | The standing non-reg wrapper across all games (controller WIN% + occurrent/continuant), with a `field_module?` column. Writes `NONREG_SCORECARD.md`. |

### Generated artifacts (not source)
`wm_<game>.pt` (checkpoints) · `BFO_SCORECARD_<game>.md` · `NONREG_SCORECARD.md` · `NONREG_PERCEIVED.md` ·
`PERCEIVED_SEED_PROBE.md` · `logs/` (run logs).

## Getting started — reproduce the 5-game ladder in one command
From a fresh clone (Python 3.9, `pip install -r requirements.txt` into `.venv`):

```bash
# trains the world model, runs the BFO, and plays the perception-only controller for ALL 5 games
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python full_architecture/reproduce.py
#   → prints + writes REPRODUCE_SCORECARD.md ; add --skip-train to reuse the shipped wm_<game>.pt / proposer checkpoints
```

Expected 5-game scorecard (see `../SECTION1_SCORECARD.md` for the full table):

| game | world-model BFO | perceived WIN% vs random |
|---|---|---|
| pong | PASS | 21% vs 0% |
| breakout | PASS | 100% vs 17% |
| combat | PASS | ~chance (perception-precision gap, documented) |
| space_invaders | PASS | 62% vs 17% |
| pacman | PASS | 50% vs 30% (competent bar) |

All five run the SAME code, differing only in `config.py`. `PYTORCH_ENABLE_MPS_FALLBACK=1` is required on Apple MPS.

## How to run

```bash
# train / eval the world model (one game)
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python full_architecture/world_model.py train <game>
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python full_architecture/world_model.py eval  <game>

# retrain + BFO-eval all 4 phase games
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python full_architecture/retrain_all.py

# oracle-state controller non-reg (validates the controller)
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python full_architecture/nonreg.py

# NO-ORACLE end-to-end controller non-reg (FA.2.5 — the hard gate)
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python full_architecture/perceived_controller.py

# perceived-seed de-risk probe
PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python full_architecture/perceived_seed_probe.py
```

`games` are `pong` · `breakout` · `combat` · `space_invaders` · `pacman`. `PYTORCH_ENABLE_MPS_FALLBACK=1` is
required (the field module's `grid_sample` backward falls back to CPU on Apple MPS).

## Dependencies on other phases (reused, not forked)
- `simulator/` — the canonical self-contained sims (via the `phase2/sim` symlink).
- `phase0/proposer.py`, `train_proposer.py`, `foveal.py` — the perception modules (Proposer, `_chan` M1 build, M2 moments).
- `phase1/jepa/` — `EntityJEPA` (binder + predictor), `residual_field.ResidualCoupling` (the field module).
- `phase2/portability/` — `EntitySeed` (agency effector detection), `combat_orientation_state` (device + VICReg).
- `phase4/nonreg_allgames.py` — the multi-channel value + horizon-AWR planner (reused verbatim).
