# GENERALIZATION rung 1 — UNSUPERVISED BINDING (honest, appearance-free): substantially established, paddle precision open

## Verdict
The first pass (v1) was **retracted** — it seeded slots from appearance constants (`ball=255`,
`paddle=200-at-bottom`), re-deriving the true positions from rendering constants, so its "transparent
swap" (corr 1.000) was vacuous and did not port. Redone with **two appearance-free, training-free
primitives**, rung 1 is **substantially established**: an entity seed exists with **no pixel-value or
region constants**, and the binder's specialization survives it. The one open lever is **paddle seed
precision (~7px vs a ~3px budget)** — the same precision theme as everywhere else, now quantified.

## The key finding — two free primitives are COMPLEMENTARY
| entity | temporal differencing (motion) | CNN feature-peak (spatial-softmax, frozen conv1) |
|---|---|---|
| **ball** (small, always moving) | ✅ 100% find, **1.0px** | ❌ best channel 0.77/0.67, 36.7px |
| **paddle** (wide, 83% at-rest) | ❌ 9% find at-rest (motion = moving EDGE only) | ✅ **6.6px at-rest / 7.0px moving** (ch#15, corr_x 0.96) |

Each primitive covers the entity the other misses, with **zero appearance constants**:
- **Ball ← motion.** A small object's motion blob ≈ its center (1px). Always moving → always found.
- **Paddle ← feature keypoint.** A frozen conv1 channel peaks on the paddle; spatial-softmax gives its
  center *whether it moves or not* (6.6px at rest = 7.0px moving), solving the at-rest case motion can't.
- **conv3 (7×7) is too coarse** for either (ball 68px, paddle 15px) — localization lives in conv1.

## Why each single approach alone fails (the honest mechanism)
- **Motion → paddle:** temporal differencing localizes the moving *edge* of an extended object; the
  paddle is ~10px wide, so its motion sliver sits ~half-width off center, and 83% of the time it doesn't
  move at all. Naive persistence drifts (~48px) because reacquisition is unreliable.
- **Feature-peak → ball:** spatial-softmax averages over a channel's whole response; the frozen encoder
  was never trained for keypoint-peaked channels (the position-indexed read did localization
  externally), so no single channel is unimodal on the 2px ball → the expected location is pulled to
  distractors (36.7px).

## Stage 3 — REAL gates under the appearance-free combined seed (ball motion ~1px, paddle keypoint ~7px)
| seed | ball-slot [ball / paddle] | paddle-slot [paddle / ball] |
|---|---|---|
| **combined appearance-free** | **1.00 / 0.06** | **0.95 / 0.06** |
| true-position reference | 1.00 / 0.05 | 1.00 / 0.01 |

The specialization diagonal **holds** under a realistically imperfect seed; the only cost is paddle-slot
**0.95 vs 1.00** — directly attributable to the 7px paddle keypoint error. (Identity by temporal
continuity, already game-agnostic; grid→world is a fixed 2-param calibration, not per-frame supervision.)

## Stage 4 — seed-precision → downstream budget (quantified in Breakout, before game #2)
Inject px jitter into the seed; measure binder + downstream (`jepa/gen1_binding_v2.py`):
| jitter σ | ball-slot R²(ball) | paddle-slot R²(pad) | bounce-rollout err |
|---|---|---|---|
| 0px | 1.00 | 1.00 | 13.8px |
| 2px | 1.00 | 1.00 | 15.4px |
| 3px | 1.00 | 1.00 | 15.8px |
| 4px | 1.00 | 0.99 | 17.7px |
| 5px | 0.99 | 0.99 | 22.2px |

- Specialization (RF-8 local read) tolerates ~5px; **downstream rollout sets the real budget ≈ 3px**
  (graceful to ~3px, accelerates past ~4px).
- Ball detector (1px) ✅ inside budget. Paddle detector (~7px) ❌ over → the open lever.

## FREE-vs-IMPORT decision (the spec's gate)
**Qualified FREE.** A game-agnostic seed exists from existing signals (motion + frozen feature peaks),
**no keypoint trainer built, no import strictly required**, and the dynamics recipe is untouched. The
caveat is precision: the paddle seed (~7px) exceeds the ~3px downstream budget, costing ~0.05
specialization R² and ~+6px rollout. Two honest paths from here (user's call):
1. **Keep the free combined seed**, accept the quantified paddle-precision cost, and treat tightening it
   as part of the standing precision lever (refine channel selection / multi-channel keypoint / motion
   accumulation to recover the paddle center).
2. **IMPORT Transporter** (co-trains keypoint-structured features) for a tighter *unified* keypoint that
   would also give a clean ball keypoint — heavier, most-portable, but a real perception dependency.

## What is / isn't banked
- **Banked:** an appearance-free entity seed (motion ball + feature-peak paddle); the paddle keypoint
  localizes **at rest** (the hard case); specialization survives the imperfect seed (0.95–1.00); the
  seed-precision→downstream budget (~3px) is measured in Breakout.
- **NOT banked:** a *precise* (<3px) appearance-free paddle seed; a single unified keypoint front-end;
  cold-start discovery without the eval-proximity identity crutch. So rung 1 is substantially — not
  fully — established; rung 2 should wait until the paddle seed is within budget.

## Artifacts
`jepa/gen1b_keypoints.py` (Stage 1 free-vs-import + Stage 2 static + Stage 3 real gates),
`jepa/gen1_binding_v2.py` (game-agnostic motion detector + at-rest test + Stage-4 robustness curve),
`results/gen1b_keypoints.npz`. v1 (`jepa/gen1_binding.py`, appearance-seeded) retained only as the
seed-source-agnosticism check. Baseline: clearing rate 10–14 bricks/1000 ticks (`results/g3b_winsweep.npz`).
