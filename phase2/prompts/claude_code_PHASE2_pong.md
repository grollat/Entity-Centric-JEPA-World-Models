# Claude Code — Phase 2: a second game (Pong) via ONE multi-game simulator

> This is the single Phase-2 spec — the portability science (Part B) built on top of a unified
> multi-game engine with a game-select (Part A), not a parallel `pong_sim/`.
> GATED on rung-2 close (gated-coupling routing done + de-privilege/clearing/BFO). Porting a
> half-scaffolded model proves nothing — the de-scaffolded pipeline must be what's ported.

## Goal (two parts)
- **A · Engineering:** refactor `breakout_sim/` into ONE game-agnostic engine with a **game-select first
  screen**, adding **Pong** as game #2 — so games live in one place, not scattered.
- **B · Science:** the **portability test** — does the FROZEN, de-scaffolded `jepa/` pipeline learn
  Pong's entity dynamics with **~0 core changes**? That's the real "general, or just Breakout?" answer.

---

## PART A — unified multi-game simulator (the structure you asked for)
Generalize the engine so a game is a plug-in behind a common interface; the model and data loaders never
fork.

- **Common interface — `GameCore`:** `reset(seed)`, `step(action)`, `info()`. `info()` exposes a
  **generic entity schema** (a list of entities with position/velocity, a flagged **effector**, and an
  optional **field** for many-static-mutable entities) — NOT Breakout-specific keys. Breakout and Pong
  each implement it.
- **Shared `Renderer`:** renders any game's state to the 84×84 grayscale (+ RGB) the model already
  consumes. One renderer, game-agnostic (draw the entities the schema lists).
- **Game registry:** `GAMES = {"breakout": BreakoutCore, "pong": PongCore}`.
- **`env.py`:** `BreakoutEnv` → generic `GameEnv(game="…")`; obs = pixels, info = true state. Same
  interface, so `jepa/data.py` replays either game's records unchanged.
- **`play.py` first screen = a game-select menu** → launches the chosen game (keep the human-play +
  record buttons). This is the "select game on the first screen" ask.
- **`run.py` / `record.py`:** add `--game {breakout,pong}`; records store **game id + seed + actions**
  (still bitwise-replayable). Keep determinism: extend `tests/test_sim.py` so BOTH games pass the
  replay/physics gate.
- **Do NOT fork the model or loaders.** They consume pixels + the generic `info` schema. If the schema
  needs a Breakout-specific shim, that's a portability finding (log it, Part B).

**Pong specifics (game #2):**
- Entities: **ball**, **my-paddle** (action-driven, **vertical**), **opponent-paddle** (scripted/tracking
  policy, vertical). **No brick field.**
- Note the deliberate stressor: Pong's effector moves on the **vertical** axis (Breakout's is horizontal),
  so action→effector and any english/angle machinery are tested on a *new axis* — a real port, not a
  relabel.
- Deterministic, replayable, privileged `info` (the controlled first port; ALE/no-true-state is later).
- Policies: a tracking opponent + a random/coverage policy (for decorrelated probes), same as Breakout.

## PART B — the portability test (the claim)
**`jepa/` is FROZEN as source.** Only the sim + a game-config (entity count / num_slots / action set) are
new. **Every edit forced on `models.py` / `transporter_seed.py` / the predictor is a caught Breakout
assumption — log it.** Retrain weights on Pong (the architecture+recipe port, not the checkpoint).

- **STAGE 0 — portability ledger (headline):** the line-by-line diff of what the core needed to run+bind+
  predict Pong. Pre-registered: encoder / seed / binder / predictor / gated coupling = **~0 changes**;
  only sim+config new. Classify any change (genuine generality gap vs config-that-should-be-config).
  → `phase2/results/portability_ledger.md` — **this is the deliverable**; the rest is evidence.
- **STAGE 1 — pixels-only seed ports:** Transporter trained on Pong; identity assigned by the UNCHANGED
  rules — my-paddle = action-correlated mover (effector), ball = dominant 2D-mover, **opponent paddle =
  the new case** (a mover NOT action-driven). Gate: identity stable ≥99%, seed within budget. Same
  criteria as GEN1c, no new rules.
- **STAGE 2 — binding specializes** at a NEW entity count (ball + 2 paddles = 3 dynamic vs Breakout's 2):
  specialization diagonal on random-policy Pong data; off-diagonals low. `num_slots`/`n_dynamic` = config.
- **STAGE 3 — predictor learns Pong + the opponent:** beat constant-velocity on Pong wall/paddle bounces
  (the Breakout result on new geometry); AND model the **opponent paddle's** motion vs a static/CV
  baseline (the one new structural demand — inter-agent dynamics).
- **STAGE 4 — gated coupling correctly INERT:** Pong has no field, so the `gate(0)=0` coupling should
  fire ~nowhere (no field structure → no interaction → ~0 functional influence on every slot). Verify it
  — measured **functionally**, not by ‖corr‖ (the rung-3 lesson). A spurious firing = field leak. This
  is a strong portability check: the field machinery stands down when the world has no field.
- **STAGE 5 (optional) — recipe cross-game:** if Pong needs an interaction the base predictor averages
  out (e.g. paddle-angle/english on the vertical axis), apply the decorrelate-cover-condition recipe
  unchanged. A pass = the recipe's cross-GAME instance (strongest claim). Only if 0–4 pass.

## Verdict / honest scope
Report: the ledger (core lines changed, target ~0), seed identity incl. opponent, binding diagonal at 3
entities, predictor-beats-CV + opponent modeling, coupling inert (functional). Frame honestly: this is the
**near-neighbor port with privileged eval** — it tests that ball/paddle/bounce/seed/binder/predictor port,
the field machinery stands down, and the recipe transfers; it does NOT yet claim a far game or
no-true-state (ALE), which is the next rung (now unblocked by unsupervised binding). State what ported and
what's still owed.

## Guardrails
- One engine, game registry, game-select first screen — no parallel `pong_sim/`.
- `jepa/` frozen as source; only sim+config new; every core edit logged as a finding.
- Same gates/criteria as the Breakout rungs — do NOT invent easier bars for Pong.
- Functional metric for the inert-coupling check (not magnitude). Privileged state eval-only; pixels-only
  model path. Determinism gate must pass for both games.
- HOLD at the verdict; far-game/ALE is a separate later pass.

## Artifacts
Refactored `breakout_sim/` → game-agnostic engine + `GAMES` registry + Pong + game-select `play.py` ·
extended `tests/test_sim.py` (both games) · `phase2/results/portability_ledger.md` (headline) ·
`phase2/results/{seed,binding,predictor,coupling_inert}.npz` · `PHASE2_PONG_REPORT.md`. Reuses the
`jepa/` pipeline unchanged (the point); new training = the model retrained on Pong.
