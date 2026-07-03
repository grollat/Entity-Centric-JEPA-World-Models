# EXPERIMENTATION PROTOCOL — one canonical codebase, snapshot per phase

The rigor rule that ends silent forks. We got good empirical results with **four different versions of the model**,
so it was unclear the *unified* architecture works. From now on there is exactly ONE working copy of each thing.

## The two canonical folders (the only places code is EDITED)
1. **`full_architecture/`** — the ONE implementation of the whole model: perceptor, world model, predictor, planner.
   Every architecture change (any phase) is made HERE. No per-game / per-phase model forks
   (`si_world.py`, `pac_world.py`, … are deprecated). Per-game specifics live only in `full_architecture/config.py`:
   `(sim, action set, reward)`.
2. **`simulator/`** — the ONE implementation of every game sim + the shared renderer. Every sim change (new game,
   new sprite, tweak) is made HERE. No per-phase sim copies.

Everything else (per-phase scripts, analysis, figures) may import these but never re-implements them.

## Snapshots (records, not working copies)
- A phase's `phaseN/results/` gets a **snapshot** of `full_architecture/` + `simulator/` **only at phase closure**,
  tagged with a date + a one-line architecture-version note. Snapshots are read-only records of "what produced these
  results" — they are never edited and never imported by live code.
- Phases are snapshotted **from the unification date (2026-07-02) forward**; earlier phases are not reverse-snapshotted.
- The per-phase results folder also holds that phase's `nonreg` scorecard + a play GIF at closure.

## The standing gate (run before ANY architecture change is "done")
- `full_architecture/nonreg.py` re-runs across ALL games. A fork or a dropped capability shows up immediately as a
  regression vs the FA.0 baseline (`FULL_ARCHITECTURE.md`). No change ships red.
- **Capabilities are additive, never dropped** — every feature validated in any phase survives in the unified model
  (the field module + associator + predictive-coding loop are the cautionary tales; see `FULL_ARCHITECTURE.md`).

## Code ↔ docs stay in sync
- `paper/perceptor_reference.tex` (Parts I–II) + `paper/planner_reference.tex` (Part III) ARE the documentation of
  `full_architecture/`. Every doc module must have a code home (the FA.1 completeness table); any capability added to
  code is added to the docs (and recompiled) in the same pass. Docs never drift from code.

## Governing rules (unchanged)
- **Perception-only** (a module must run if `g.info()` were deleted) · **no hand constants** (measured-not-hand-set).
- **Grep-clean:** no game name on the model path except in `config.py`.

## Directory contract (quick reference)
```
full_architecture/   ← EDIT here: perceptor, world model, predictor, planner (+ config.py = sim/action/reward only)
simulator/           ← EDIT here: all game sims + renderer
phaseN/results/nonreg_snapshot/<date>/   ← READ-ONLY snapshots of the two above, taken at phase closure
FULL_ARCHITECTURE.md ← the component map + completeness table + FA.0 baseline
EXPERIMENTATION_PROTOCOL.md ← this file
```
