# BFO probing framework — a game-agnostic world-model scorecard

## What this is
A reusable instrument: `jepa/bfo_probe.py` is a probe ENGINE with **zero game constants**; all game
knowledge lives in a declarative `ExpectedModel` SPEC (`jepa/bfo_specs/breakout.py`) that says what
entities/qualities/events/roles to expect and *how to read each from ground truth* (eval-only — the
spec is a yardstick, never a training signal). Each probe = **DECODE + BASELINE + USE-check**, so a
structure that's merely linearly readable caps at `ENCODED`; it must be *acted on by the dynamics* to
score `ENCODED+USED`. Output is a scorecard organized by the BFO tree. **Cross-game test = write a new
spec, run the same engine, compare scorecards.**

## Status legend (two axes: decode × use)
`✓ ENCODED+USED` · `~ ENCODED (use weak)` · `▷ USED (decode weak)` · `! WEAK` · `✗ ABSENT` · `— N/A-degenerate`
The `▷` cell is the inverse of the decodability-isn't-having guard: a structure the model demonstrably
*uses* (counterfactual/ablation) even though a linear probe of it is weak.

## Breakout scorecard (base model `entity_jepa_phaseB1_motion.pt`) — 4/13 encoded+used, 10/13 present
| BFO category | element | status | reading |
|---|---|---|---|
| CONTINUANT | ball, paddle | ✓✓ | bound + dynamically separable (sep 19× / 6×) |
| CONTINUANT | brick | ✗ | not in the base slots (bal-acc 0.56≈chance) — bricks live in the *separate* field-injection modules, not the base latent |
| QUALITY | ball.position, paddle.position | ✓✓ | R²1.00, perturb-along-direction USE 1.00 |
| QUALITY | ball.velocity | ~ | R²0.80 decoded, but USE weak = the precision-limited part |
| QUALITY | paddle.velocity | ! | R²0.34 (discrete paddle moves, stride-3 aliased) |
| QUALITY | paddle.shape, brick.position | —— | constant in Breakout → N/A, not pass/fail |
| OCCURRENT | paddle/wall/brick events | ~~~ | **10–24× lift** decodable in the latent, but the smooth first-order predictor does NOT enact them (participant Δ <1) — events are *readable, not simulated* |
| OCCURRENT | life_lost | ✗ | too rare to evaluate (≈0 test positives) |
| PARTICIPATION | brick_destroy:{ball,brick} | ~ | which cell is hit is strongly decodable (R²0.98); ablation effect weak |
| ROLE | effector (=paddle) | ▷ | action drives the paddle slot **4.1×** more than others (counterfactual), though a linear realizer-decode is stride-aliased (0.45 vs base 0.33) |

## What Breakout can / can't establish (honest scope)
- **Can:** that the base model is a clean **entity + position** world model — continuants bound,
  positions encoded *and used*, the effector role causally isolated. This is the load-bearing core.
- **Can't, here:** occurrents and velocity get only `~`/`!` — the latent *contains* the events (big lift)
  but the smooth predictor doesn't *enact* them, and velocity is precision-limited. That is the same
  events/precision ceiling seen across the project, now localized on a BFO map.
- **Degenerate-in-Breakout (cross-game only):** shape and per-cell brick.position are constant here →
  N/A; role/shape structure can only be exercised in a game where they vary.
- **Caveat:** the scorecard scores *whichever ckpt you pass*. `brick ✗` reflects the base model; the
  combined model (with the brick field-injection modules) would score the brick continuant — a useful
  next comparison the framework makes trivial.

## Why this shape ports
Engine + scorecard are fixed; only the declarative spec changes per game. "The same BFO inventory is
encoded+used in game 2" becomes a glance-level scorecard diff instead of a pile of ad-hoc numbers —
the falsifiable cross-game generalization claim.

## Artifacts
`jepa/bfo_probe.py` (engine + 5 probes + scorecard), `jepa/bfo_specs/breakout.py` (spec),
`results/bfo_scorecard_breakout.{md,json}`.
