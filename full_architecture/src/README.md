# Entity-centric JEPA world model + perception-only controller

A single architecture that learns to *see*, *predict*, and *play* five games — **pong, breakout, combat,
space_invaders, pacman** — with **zero game-specific code on the model path**. This folder is the fully
self-contained implementation: everything the architecture needs (perception front-end, world model, planner,
the simulator, and the vendored JEPA building blocks) lives under `src/` with no reach into the historical
`phaseN/` research folders.

---

## The governing invariant (read this first)

> The model may see **only through perception**. The simulator's privileged state `g.info()` (true entity
> positions, sim config) is permitted in **exactly two** places, and never feeds a deployed action:
> 1. as a **data-generation teacher** while *collecting* episodes (like the sim itself — it drives exploration,
>    not the policy), and
> 2. inside an **eval-only scorer** (`world_model_eval.py`) that grades how well the perceived latent decodes
>    to true positions.
>
> On the deployed play path (`perceived_controller.py`), the action is a pure function of **perceived** state.
> No game name appears anywhere on the shared model path — it is grep-enforced; the only per-game code is
> `config.py` (sim, action set, reward, win criterion).

The world-model training path is now **fully self-supervised**: the binder's slot seed comes from the
proposer's own detections (`perceived_state.perceived_seed`), not from `config.role_slots`. `g.info()` survives
only in the eval scorer.

---

## Data flow (one frame)

```
                 render_soft            _chan (m1_opponency)          proposer.detect
   sim state  ───────────────▶ soft-RGB ───────────────▶  M1 [L,RG,BY,magno]  ───────────────▶  K keypoints
  (g.step)          84×84          4×84×84   (colour-opponent + magno motion)        + presence + appearance e
                                                                                              │
                          ┌───────────────────────────────────────────────────────────────────┘
                          ▼
        perceived_state:  effector = argmax R²(action → displacement)   [agency, game-general]
                          movers   = present non-effector keypoints, screen-y ordered
                          heading  = M2 anisotropy-gated barrel (foveal moments)
                          │
          ┌───────────────┴────────────────────────────┐
          ▼                                             ▼
   PERCEIVED SEED (world model)                  CONTROLLER STATE (planner)
   POS[ns,2], PRES[ns]  ─▶ EntityJEPA.bind ─▶     [eff_xy,cosθ,sinθ] + 5×[dx,dy,vx,vy,pres,cosΔ,sinΔ]  (SDIM=39)
        + W3 occupancy field (dense 6×6)                 │
          ▼                                              ▼
   relational predictor (roll K steps)          MultiChannel value (4 reward channels, k-means centroids)
        │                                              │
        ▼                                              ▼
   BFO scorecard (eval-only)                     horizon-AWR policy  ─▶  argmax  ─▶  action
```

---

## Layout

```
full_architecture/
  src/
    model/     the architecture — code that trains/runs/deploys the model, + checkpoints/
    probe/     measurement & inspection — reads the model, never part of it
    retrain_selfsup_all.py · retrain_all.py · reproduce.py     top-level drivers
    README.md
  results/     gifs + BFO scorecards + reports — regenerated each run (drivers wipe it first)
```
`model/` never imports from `probe/` (clean one-way layering). `model/` files put `model/` on `sys.path`; `probe/`
files add `model/` too; the drivers add both. Everything resolves inside `src/` — the `phaseN/` tree can be deleted.

## Subsystems & files (all paths relative to `src/`)

### 1. Per-game config — `model/config.py`
The **only** game-specific code on the path: `ACTIONS`, `NS` (slot count), `reward`, `WIN`, `MAXSTEP`, and the
generic `role_slots` extractor (effector + validated roles — used by the *oracle* baseline and the eval scorer,
**not** by the self-supervised training path).

### 2. Perception front-end (P1/M1 + P0 proposer)
| file | role |
|---|---|
| `softcolor.py` | `render_soft` — soft-colour RGB render (the proposer's input; anti-aliased so gradients flow). |
| `m1_opponency.py` | M1 colour-opponent channels [L, RG, BY] + magnocellular motion. |
| `foveal.py` | M2 pose read — 2nd/3rd-moment orientation (θ, elongation, barrel direction) on a foveal patch. |
| `train_proposer.py` | `_chan` (RGB → M1 4-ch, the WM's exact front-end) + the proposer's self-supervised training (transport-recon + coverage). |
| `proposer.py` | `Proposer` — K=8 unordered keypoints + presence + appearance, transporter-style (reuses `jepa.transporter`). |
| `perception.py` | `detect` / `detect_batch` — load the per-game proposer checkpoint and return the detection set. Replaces `role_slots` on the deployed path. |
| `perceived_state.py` | Turn detections into (a) the **perceived seed** for the world model and (b) the **controller state** for the planner. Effector by agency; movers by **channel-stable identity** (`_mover_channels` — each slot pinned to a persistent proposer channel so identity survives crossings, *not* re-sorted by screen-y each frame); velocity by finite-diff; heading by M2. |

### 3. World model — `model/world_model.py`, `probe/world_model_eval.py`
`EntityJEPA` (vendored, `jepa/models.py`): a **conditional binder** that binds M1 pixels to slot latents at the
seed positions, a **relational predictor** that rolls slots forward under an action, and a **W3 occupancy
field** (`jepa/residual_field.py` `ResidualCoupling` + a dense 6×6 grid) that carries dense structure (bricks,
walls, the alien formation, pellets) as occupancy rather than slots. `train` optimises VICReg-style
invariance/variance/covariance + motion-weighted prediction + orientation. `world_model_eval.py` is the
**eval-only BFO scorecard**: continuant R² (position decode), slot-std (collapse), rollout-vs-constant-velocity
@junction (does the model beat a dumb extrapolator), effector agency — scored against **matched `g.info()` GT**.

### 4. Planner / controller — `nonreg_allgames.py`, `perceived_controller.py`
`nonreg_allgames.py`: the **multi-channel value** (`MultiChannel` — N=4 reward channels discovered by k-means++
on returns, soft responsibilities, per-channel horizon-truncated returns) + horizon-**AWR** policy, plus the
`ADAPT` per-game data-gen heuristics (data only) and `gstate` (the 39-d state). `perceived_controller.py`:
deploys the value + policy on the **perception-only** state and measures WIN% vs the oracle baseline.

### 5. Vendored building blocks (kept as-is)
- `jepa/` — the trimmed JEPA package: `models` (EntityJEPA), `residual_field` (W3 field), `transporter`
  (spatial-softmax keypoints), plus their internal deps (`data`, `motion`, `phaseb`, `train`). 41 unused
  research modules were pruned.
- `simulator/` (aliased `sim/`) — the five-game simulator + `Renderer`.
- `portability/combat_orientation_state.py` — minimal `get_device` + `covariance_loss` utilities.
- `pac_world.py`, `si_control.py` — Pac-Man / Space-Invaders data-gen teachers (data only).

### 6. Probes & drivers
| file | what it does |
|---|---|
| `probe/world_model_eval.py` | BFO scorecard (continuant R² / slot-std / rollout-vs-CV @junction / agency) → `results/`. |
| `probe/inspect_slots_gif.py` | per-slot world-model rollout GIF (`[game] [oracle] [seeds…]`) → `results/`. |
| `probe/perceived_controller.py` | deploy the controller perception-only, measure WIN% vs the oracle baseline. |
| `probe/pacman_play.py`, `probe/pacman_probe.py` | Pac-Man deploy / perception probe. |
| `probe/perceived_seed_probe.py` | grade the perceived seed vs the oracle seed. |
| `probe/nonreg.py` | all-five non-regression gate. |
| `retrain_selfsup_all.py` | **wipe `results/`, then retrain all 5 (channel-stable perceived seed) + BFO.** |
| `retrain_all.py`, `reproduce.py` | retrain-all / one-command train+BFO+play. |

`model/checkpoints/` holds the proposers (`proposer.pt`, `proposer_si.pt`, `proposer_pacman.pt`), the per-game
world models (`wm_<game>.pt`), and the oracle-seed baselines (`wm_<game>_oracle.pt`).

---

## Running

MPS-fallback flag required. Drivers run from `src/`; single modules from their own folder:

```bash
cd full_architecture/src
VP=../../.venv/bin/python
PYTORCH_ENABLE_MPS_FALLBACK=1 $VP retrain_selfsup_all.py                 # wipe results, retrain all 5 + BFO
PYTORCH_ENABLE_MPS_FALLBACK=1 $VP reproduce.py                           # full pipeline, all 5 games
cd model && PYTORCH_ENABLE_MPS_FALLBACK=1 ../$VP world_model.py train combat   # train one world model
cd probe && PYTORCH_ENABLE_MPS_FALLBACK=1 ../$VP inspect_slots_gif.py pong     # per-slot rollout GIF → results/
```

**Discipline:** any change to the shared model path (perception / seed / world model) invalidates every
checkpoint → rerun `retrain_selfsup_all.py` for all five (it wipes `results/` first so outputs never mix runs).
Checkpoints load from `model/checkpoints/`; outputs (gifs, scorecards, reports) go to `full_architecture/results/`.
