# Research plan — Section 1 (simple games) and the bridge to Section 2

_Set 2026-06-14, after Phase 2 (Pong) closed: the frozen entity-JEPA architecture + recipe port to a
structurally different game with zero game-specific model/training code._

## The strategic decision (grollat, 2026-06-14)
**Do not chase open-loop precision.** Humans are not numerically precise; they use feedback and aiming
aids. The entity-centric resolution of the precision limit is **another entity**: a *target-mark* the
model binds and rolls out *from* (short horizon, small drift) plus feedback correction — "the model uses
a tool." Precision is therefore sidestepped, not solved, and the program advances along the **games
ladder** to demonstrate the architecture's generality, closing Section 1 with a **training-efficiency**
evaluation across the simple games. Then outline Section 2 (complex games).

## Section 1 — the simple-games ladder (each adds ~one structural demand)
The constant across every rung: the **frozen Phase-1 architecture + recipe**, the **game-general seed**
(effector by action-correlation; others by salience; no names/axes/counts), **field-as-residual + gated
coupling** (inert where there's no field), and the **portability ledger** (zero game-specific
model/training code; only capacity numbers change). Same four gates each game (G-seed, G-bind, G-pred,
G-field), plus the new-demand gate per rung.

| phase | game | ONE new structural demand | carries over | new gate | status |
|---|---|---|---|---|---|
| 1 | Breakout | (baseline) ball/paddle/bricks, english | — | — | ✅ done |
| 2 | Pong | an **opponent agent** (2nd paddle, own policy) | ball/paddle/bounce, recipe | opponent modeled (G-pred) | ✅ done |
| 3 | **Combat / tanks** | **entity spawning** (projectiles appear/disappear) + **feedback aiming** at a mover | opponent (Pong), effector, recipe | **G-spawn** (a spare slot binds a newly-appeared projectile); **target-mark aiming** beats model-free in fewer shots | ▶ next |
| 4 | **Space Invaders** | a **field with its own dynamics** (the alien grid moves/shifts) + spawning bullets | spawning (Combat), field-as-residual | **G-fielddyn** (the field is mutable AND moving, predicted forward) | queued |
| 5 | **Ms. Pac-Man** | **maze topology** (walls constrain motion) + **multiple adversaries** + a **global-state modifier** (power pellet) | multi-agent (Pong×N), fields | **G-topology** (motion respects walls); global-state flips adversary dynamics | queued |
| — | **efficiency eval** | the original thesis, quantified | all working games | entity-JEPA vs pixel-CNN/MLP **sample-efficiency** curve | closes §1 |

### Notes per rung
- **Combat (phase 3):** the field is again inert (no static field) — so the new machinery is (a)
  **spawning**: `n_dynamic` is a capacity; a fired projectile must be bound by a *spare* slot via the
  salience-ranked seed + tracking, and freed on despawn — variable entity count handled by capacity, not
  logic; and (b) **feedback aiming** via the target-mark entity (the precision sidestep). Combat is the
  first game where the **sample-efficiency** story is natural (feedback → fewer shots), so it pre-figures
  the closing eval.
- **Space Invaders (phase 4):** the brick field was mutable but static-in-position; here the field
  **moves**. This is the first real test of field *dynamics* (on Pong the field was inert; on Breakout
  static). Tests that the residual field can be predicted forward as it translates.
- **Ms. Pac-Man (phase 5):** topology (walls) is genuinely new — motion is no longer free; plus
  global state (power pellet inverts ghost dynamics). Hardest of the simple set.

### Closing Section 1
With the four games working, run the **sample-efficiency** evaluation that was the original thesis:
entity-JEPA vs a pixel-prediction CNN/MLP baseline, measured as data/episodes to reach a competence
threshold, across the games. Section 1's claim: *one frozen entity-centric architecture + recipe ports
across simple games with no game-specific code, and is more sample-efficient than a holistic baseline.*

## Section 2 — the bridge to complex games (outline only)
Section 1 deliberately uses toy renders, discrete actions, full privileged eval state, deterministic
dynamics. Section 2 lifts these, one axis at a time:
- **Richer perception / background** — textured/animated backgrounds and distractors (tests that the
  residual field and the salience seed survive clutter; the focus/SNR rung becomes live here — a complex
  field finally creates the signal-to-noise pressure that Breakout could not).
- **More complex actions** — compound/continuous actions, multiple simultaneous effectors (the
  discovered-effector routing generalizes to *a set* of action-correlated slots).
- **No privileged state (ALE / real Atari)** — the wild test, now feasible because binding is
  unsupervised; forfeits true-state probes, so eval shifts to behavior + the BFO scorecard read from
  learned slots.
- **Stochastic / partial observability and long-horizon credit** — Dreamer/IRIS/MuZero territory; the
  point where "world model for planning" meets the literature head-on.
Section 2 is scoped after Section 1 lands; this is the direction, not a commitment.

## Reusable instruments carried throughout
The portability **ledger** (would this code train the next game unchanged?), the **slot-reliance** probe,
**magnitude-vs-influence** (functional routing), the **BFO scorecard** (cross-game = spec swap + diff),
**decode-vs-use**, and **recognize-the-unmeasurable** (defer precision/SNR-gated quantities to the regime
where the task makes them measurable).
