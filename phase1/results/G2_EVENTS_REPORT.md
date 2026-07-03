# G2 — reward/event heads, and the measured blindness to non-seeded entities

## Headline (a negative result that defines the next architecture phase)
**The scaffolded entity model is blind to non-seeded entities — measured.** Events living entirely in
the *seeded* slots (ball, paddle) are predictable; the *un-seeded* brick grid is not, and even handing
the grid in as a flat input does not close the gap (it needs spatial structure). This localizes exactly
what an unseeded-entity representation must provide.

## One-step event F1 (head on the FROZEN protected model `entity_jepa_phaseB1_motion.pt`)
| event | base rate | slots-only AP / best-F1 | + observed grid (B-light) AP / best-F1 |
|---|---|---|---|
| **brick_hit** | 2.9% | **0.16 / 0.24** | **0.34 / 0.38** |
| paddle_bounce | 2.5% | 0.44 / **0.67** | 0.42 / 0.62 |
| wall_bounce | 1.6% | 0.33 / 0.45 | 0.20 / 0.34 |
| life_lost | 0.1% | 0.20 / 0.43 | 0.17 / 0.34 |

## Reading
- **paddle_bounce is predictable (F1 0.67)** from slots alone — it lives entirely in the seeded
  ball+paddle slots (ball approaching paddle plane + paddle x). The head works where the info exists.
- **brick_hit is NOT (slots-only AP 0.16 ≈ the "ball entered the brick region" heuristic floor).** The
  slots encode the ball heading into the region but not *which bricks are present*, so the head can't
  separate a hit from a gap. This is the representational gap: the conditional scaffold seeds ball+paddle;
  bricks are only generic static context, never tracked.
- **B-light (feed the observed brick-occupancy grid): AP doubles 0.16 → 0.34**, confirming availability
  is a real part of the gap — but **best-F1 only reaches 0.38**, well short of the 0.6 aiming gate. A flat
  MLP can't do the spatial binding "which grid cell does the ball's trajectory reach, and is it occupied."

## What this means for B-heavy (now designed from evidence, not guessed)
B-light was the cheap check that tells us B-heavy's scope: **not "wire in an input" (input alone caps at
0.38) but "learn a spatially-structured brick representation that the ball dynamics query locally"** —
brick slots or a brick-grid encoder spatially aligned with ball position, and **brick-dependent bounce
prediction** (the predictor reads current occupancy so the ball stops bouncing off already-broken bricks —
the rollout-correctness bug). That is the step from "scaffolded seeded entities" toward "unseeded learned
entities," which is the general thesis's actual frontier.

## Why we did NOT take the geometric-aiming shortcut (fork A, rejected)
Aiming with an externally-fed grid would produce an impressive GIF while the model stays internally blind
to bricks — an artifact a skeptic correctly discounts once they learn the grid was supplied. The project's
discipline is not letting outputs hide what's untested. Necessity is proven when the model *represents*
bricks and uses them to predict bounces no reactive agent could — that is B-heavy, the real path.

## Artifacts
`jepa/g2_events.py` (event head + B-light grid input); checkpoints `jepa/g2_event_head.pt` (slots-only),
`jepa/g2_event_head_grid.pt` (B-light). Frozen model, no retraining of the world model.

## Next
B-heavy: spatially-structured brick representation + brick-dependent bounce rollout. Re-gate brick_hit
F1 (target > 0.6) and add multi-step event-forecast calibration before G3b aiming. Aiming (G3b) and the
sample-efficiency curve both come AFTER the model actually represents bricks.
