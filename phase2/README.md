# Phase 2 — Generalization (the real claim)

**Objective:** show the **same de-scaffolded pipeline** + the **decorrelate–cover–condition recipe**
learn a *different game's* entity dynamics. Phase 1 proved a competent entity-centric world model **on
Breakout**; everything there is Breakout evidence. Phase 2 tests whether the *architecture and recipe*
port — the actual "general, or just Breakout?" question.

**The honest metric is not "does it play well" — it is "how much of the core survives untouched when
pointed at a new game."** Every edit forced on the frozen `phase1/jepa/` code is a caught Breakout
assumption. A token grep looked clean (entity names only in comments); Phase 2 measures it for real.

## What Phase 1 handed off (the thing being ported)
The model path **names no entity** anymore:
- **Pixels-only binding** (rung 1 ✅): Transporter keypoints + appearance-free identity (effector =
  action-responsive, ball = dominant mover); seed + readout de-privileged.
- **Grid-free field** (rung 2): the non-entity state is the dense conv residual — no grid, no region
  mask, no presence/brick constants; bounce read banked (0.91); factorization holds (slot-reliance 35×).
- **Emergent routing** (rung 3 ✅): field-gated coupling (`gate(0)=0`), one shared function over all
  slots, "which entity queries the field" emerges by functional argmax (~91%) — no `BALL_SLOT`.
Durable tools carried over: the **slot-reliance probe** (are slots load-bearing or decorative?) and the
**functional vs ‖·‖ metric** lesson (magnitude ≠ influence), plus the **BFO scorecard** (game-agnostic
world-model completeness, swap the spec to compare games).

## Prerequisite (gate — do NOT skip)
The port must use the **fully** de-scaffolded pipeline. Finish the Phase-1 **rung-2 close-out** first:
de-privilege the rollout's initial field from pixels (last `# RUNG-2` `core.bricks` read) → deployed-path
audit clean; closed-loop clearing-rate; BFO residual receipt. Then `phase1` is genuinely port-ready.
(Carried open & honest: the write's *rollout-fidelity* is localized but unmeasured, entangled with the
slot-precision ceiling — a deferred cross-game concern, not a Phase-2 blocker.)

## The ladder (near → far)
1. **Game #2 — custom Pong** (near-neighbor, privileged eval kept). Adds exactly one new structural
   demand: a **second agent** (opponent paddle), reusing ball+paddle+bounce. The controlled first port.
   Spec: `phase1/claude_code_GAME2_portability.md`. Deliverable = the **portability ledger** (lines of
   core changed, target ~0) + seed/binding/predictor/coupling-inert evidence + (optional) a new
   interaction via the same recipe.
2. **Far game / no-true-state (ALE)** — the wild test, now feasible because binding is unsupervised.
   Separate, later pass.

## How Phase 2 reuses Phase 1 (frozen as source)
`phase1/jepa/` is **frozen as source** — the claim is that it ports *unchanged*. Phase-2 code adds the
new sim + a game-config only, and imports the pipeline:
```python
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "phase1"))
from jepa.g2b_brickfield import _load_frozen        # etc. — the SAME modules, retrained on the new game
```
Weights are **retrained** on the new game (the architecture + recipe port, not the checkpoint).
Run from `phase1/` for Breakout, from `phase2/` for the port; both share the root `.venv`
(`source ../.venv/bin/activate`).

## Layout (to be filled as Phase 2 runs)
```
phase2/
  README.md                    ← this (the objective)
  pong_sim/                    ← new game, breakout_sim style (pure-numpy, deterministic, pixels + eval-only info)
  results/                     ← portability ledger, seed/binding/predictor/coupling-inert, gifs
  GAME2_PORTABILITY_REPORT.md  ← the headline (what ported, what's still owed)
```
Nothing here yet beyond the objective — Phase 2 starts once the Phase-1 rung-2 close-out lands.
