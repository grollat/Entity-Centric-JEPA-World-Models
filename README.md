# Hypertrail World Model

An entity-centric JEPA world model, built and stress-tested on a custom Breakout, now being tested for
generalization. The project is split into two phases.

## `phase1/` — Breakout world model (the foundation)
Everything built and measured on Breakout: the model (`jepa/`), the sim (`breakout_sim/`), all data,
results, reports, and specs. Outcome: a competent entity-centric world model whose **model path names no
entity** — pixels-only binding (rung 1), a grid-free residual field, and emergent field routing (rung 3).
Start here: `phase1/STATUS.md` (living status), `phase1/walkthrough/` (the whole architecture in one
runnable, commented file), `phase1/architecture.html` (interactive map).
Run from `phase1/`: `source ../.venv/bin/activate && python -m jepa.<module>`.

## `phase2/` — Generalization (the real claim)
Does the **same de-scaffolded pipeline + the recipe** learn a *different* game's dynamics? The honest
metric is how much of the frozen `phase1/jepa/` core survives untouched on a new game (the portability
ledger), starting with a near-neighbor (Pong) and later a far/no-true-state game. See `phase2/README.md`.

The root `.venv` is shared by both phases.
