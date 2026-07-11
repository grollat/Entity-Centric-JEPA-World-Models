# Breakout Simulator — Build Spec (data generation + RL env)

> A custom, deterministic Breakout you control end-to-end, so you can record human play,
> let the model play programmatically, and get **true entity state for free**. It feeds the
> Entity-Centric JEPA spec: it is the source of *watch* data, the *practice* RL environment,
> and the *probe* ground truth — all from one codebase.

**Why build it instead of using ALE**
1. **Privileged true state for free.** The sim knows every entity's exact state (ball
   x,y,vx,vy; paddle x; brick grid), so probe labels and slot-binding evaluation are exact —
   no RAM scraping, no AtariARI, no CV.
2. **Determinism.** Fixed timestep + seedable ⇒ recordings are replayable, and you can store
   *just the seed + action trace* and regenerate frames losslessly (tiny datasets).
3. **Configurable entity count.** Vary brick rows/columns to directly test "generalize across
   number of entities," the core thesis.

**The one hard rule:** the model's observation is **pixels only**. True symbolic state is
exposed in `info` for evaluation/reward/debugging and **never** fed to the model. This keeps
the "learn from video" claim honest while making evaluation trivial.

---

## 1. Design principles
- **Single deterministic core** is the source of truth; everything else wraps it.
- **Pixels = observation; symbolic state = privileged info.** Hard separation.
- **Gymnasium API** so the RL practice phase and standard tooling work unchanged.
- **Replayable recordings** (seed + action trace regenerate everything).
- **Two play paths, one core:** human (real-time, keyboard) and programmatic (agent/random).
- **Configurable** for research (entity count, ball speed, reward mode).

## 2. Components (clean separation)
- **`BreakoutCore`** — pure state + deterministic physics step. No rendering, no I/O.
  `core.reset(seed) -> state`; `core.step(action) -> state, reward, terminated, truncated`.
- **`Renderer`** — `state -> RGB frame` at a requested resolution (small for training, large
  for humans). Resolution-independent because the core state is vector-based.
- **`BreakoutEnv` (Gymnasium)** — wraps core + renderer. `obs = pixels`, plus `reward`,
  `terminated`, `truncated`, and `info = {true state}`. Headless-capable and fast.
- **`HumanPlayer`** — pygame loop: keyboard → `core.step`, render to a window, record.
- **`AgentRunner`** — policy/random → env; bulk data generation and model play; vectorizable.
- **`Recorder`** — logs transitions + true state + episode metadata in the format below.

## 3. Game mechanics (deterministic)
- **Playfield:** fixed width/height in sim units; coordinate origin top-left.
- **Paddle:** horizontal bar near the bottom; moves left/right at fixed speed per tick;
  clamped to the field; configurable width.
- **Ball:** continuous `(x, y)` + velocity `(vx, vy)`; per tick `pos += vel·dt` (fixed `dt`).
  Collisions: walls reflect; paddle reflects with **angle depending on hit offset** (classic
  "english" — center = straight, edges = steeper); bricks reflect + remove + score. Ball
  speed constant (or configurable step-ups).
- **Bricks:** a grid of `R` rows × `C` columns, each on/off, with per-row point values.
  Layout configurable (this is the entity-count knob).
- **Actions (match Atari Breakout):** `0=NOOP, 1=FIRE(launch ball), 2=RIGHT, 3=LEFT`.
- **Lives:** N balls (default 5); losing the ball past the paddle costs a life; ball relaunch
  via FIRE.
- **Reward (configurable):** default = per-brick points by row; option for simple +1/brick;
  terminal win bonus when all bricks cleared; optional small negative on life loss.
- **Termination:** `terminated` when all lives lost or all bricks cleared; `truncated` at
  `max_steps`.

## 4. Interfaces
- **Observation space:** `Box(0,255,(H,W,3),uint8)` RGB, or `(H,W)` grayscale. Default render
  small (e.g., 84×84) so it maps directly to the pipeline; a preprocessing/stack wrapper
  yields the `(4,84,84)` the world model consumes.
- **Action space:** `Discrete(4)`.
- **Reward:** float per step (see §3).
- **`info` (privileged, never to the model):**
  ```
  info = {
    "ball":   {"x":, "y":, "vx":, "vy":},
    "paddle": {"x":, "vx":},
    "bricks": <R×C uint8 on/off grid> or bitmask,
    "score":, "lives":, "tick":,
    "events": [ "wall_bounce" | "paddle_bounce" | "brick_hit(r,c)" | "life_lost" ... ]
  }
  ```
  The `events` list is gold for diagnostics (e.g., verifying Phase 4 attention aligns with
  `brick_hit`/`*_bounce`). It is *evaluation only*.

## 5. Recording format (replayable + compact)
Because the sim is deterministic, the canonical record is **seed + config + action trace**;
frames and true state regenerate on replay. Optionally cache frames for speed.
- **Episode header:** `{game_id, seed, config, source: "human"|"agent:<name>"|"random",
  outcome: "win"|"loss", total_return, length}`.
- **Per-step (regenerable or cached):** `{tick, action, reward, terminated, true_state}`;
  optional `frame` (uint8) if caching.
- **Storage:** action traces as JSON/Parquet (tiny); cached frames as HDF5/Zarr/`.npz`
  (uint8). A `replay(record) -> frames, states` utility regenerates losslessly.
- **Loader:** yields `(frame_stack, action, reward, next_frame_stack, terminated,
  true_state)` for the watch loop and probe.

## 6. Human play mode
- pygame window, fixed tickrate (e.g., 60 Hz), keyboard → action (←/→ move, space = FIRE).
- Records the action stream + true state every tick; window upscales the small render for
  visibility while training pulls the small frame.
- **Control-rate alignment:** define the training/agent control frequency and frameskip once;
  record at native rate and apply the *same* frameskip to human and agent data so both yield
  identical timestep semantics. (Mismatch here silently corrupts the watch data.)

## 7. Programmatic / RL mode
- Full **Gymnasium** compliance: `reset(seed)`, `step(action) -> obs, reward, terminated,
  truncated, info`. Headless and fast (skip rendering when only state is needed; render only
  when frames are the observation).
- **Vectorized envs** (e.g., `SyncVectorEnv`/`AsyncVectorEnv`) for parallel data generation
  and practice-phase RL throughput.
- Seedable per env; deterministic given (seed, action sequence).
- This is the environment the Entity-JEPA Phase 8 (practice) RL runs against directly.

## 8. Configurability (research knobs)
- **Brick grid `R×C`** — entity-count generalization (train at one count, test at another).
- **Ball speed / launch angle** — affects the predictability horizon ρ.
- **Paddle width, lives, reward mode** — difficulty / reward shaping.
- **Determinism toggle** — fully deterministic (default) vs small stochasticity.
- **Render resolution** — small for training, large for humans.

## 9. Mapping to the Entity-JEPA pipeline
- **Watch data (Phases 1–7):** `(frame_stack, action)` from human (and agent) recordings;
  true state available for evaluation. Frames map to the `(4,84,84)` stack via the
  preprocessing/stack wrapper.
- **Probe ground truth (Phase 3):** `info["ball"]`, `info["paddle"]`, `info["bricks"]` are the
  regression targets — no RAM/CV needed.
- **Slot-binding eval (Phase 2):** compare each slot's decoded position to the true entity
  positions in `info` for an exact assignment check.
- **Attention/event check (Phase 4):** align attention spikes with `info["events"]`.
- **Practice RL (Phase 8):** the Gym env + reward.
- **Sample-efficiency sweep (Phase 9):** deterministic seeds make matched N-game splits exact
  and reproducible across the JEPA and pixel-baseline runs.

## 10. Determinism & testing
- **Replay test:** same `(seed, actions)` ⇒ bitwise-identical frames and true state.
- **Physics tests:** wall/paddle reflection angles correct; ball speed conserved; brick
  removal + score correct; no tunneling at high speed (use swept/substep collision if needed).
- **Reward test:** returns match the documented scheme; terminal conditions fire correctly.
- **Cross-platform note:** float nondeterminism can break bitwise replay across machines;
  prefer fixed `dt` and consider quantized/fixed-point positions, or cache frames when exact
  cross-machine replay matters.

## 11. Tech stack & repo
- Python + NumPy (core physics), **pygame** (human window/input), **Gymnasium** (RL API),
  HDF5/Zarr or `.npz` (frame cache), Parquet/JSON (action traces). Pure-Python core is fine
  at this scale; keep it dependency-light.
- Layout: `core.py` (BreakoutCore) · `render.py` (Renderer) · `env.py` (Gymnasium wrapper) ·
  `human.py` (HumanPlayer) · `record.py` (Recorder + replay) · `run.py` (AgentRunner / bulk
  gen) · `configs/` · `tests/`.

## 12. Build phases (acceptance per step)
0. **Core physics** — `BreakoutCore` steps deterministically. *Gate:* unit tests for
   reflection, scoring, lives, termination pass.
1. **Renderer** — state → frame at chosen resolutions. *Gate:* a rendered episode is visually
   correct; 84×84 output usable.
2. **Gym wrapper** — `obs=pixels`, `info=true state`, reward/termination. *Gate:* passes a
   Gymnasium API check; a random agent runs headless fast.
3. **Recorder + replay** — log seed+actions(+state); `replay()` regenerates losslessly.
   *Gate:* replay test is bitwise-identical (same machine).
4. **Human play** — keyboard, real-time, recording with aligned frameskip. *Gate:* a human can
   play and the recording reproduces the session.
5. **Agent runner + vectorization** — policy/random play, parallel data gen. *Gate:* generate
   N reproducible episodes; throughput adequate for the watch/practice phases.
6. **Pipeline handshake** — loader yields exactly what the Entity-JEPA Phase 0 expects, and
   `info` yields exact probe labels. *Gate:* a Phase-0 data sample loads and a linear probe
   target can be read directly from `info`.

**Reporting:** for each phase, send the passing tests + a short clip/sample so I can confirm
the data shape and determinism before it feeds the world model.
