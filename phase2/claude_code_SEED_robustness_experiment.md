# Claude Code — Seed-robustness experiment: measure perception improvement across both games

> Decision experiment (prereq before Phase 3). The Phase-2 GIF exposed a real gap: the pixels-only seed
> ranks entities by **motion salience**, which fails on slow/near-stationary entities (the Pong opponent;
> the at-rest Breakout paddle) — the "frog can't see the still fly" problem. This experiment **measures**
> how much each candidate perception mechanism recovers, **on BOTH games**, and **reports a comparison so
> grollat decides**. It does NOT pick the winner unilaterally; it produces the table and HOLDS.

## Framing (biology → candidates)
The current front-end is motion-only (magnocellular / the frog). Biology solves static perception with a
parallel **sustained/structural** channel (parvocellular: form, persistence) and **active sensing**
(microsaccades: self-motion turns static-in-world into change-on-sensor). The candidates instantiate these:

| id | candidate | biological analog | mechanism (pixels-only, game-general) | cost |
|---|---|---|---|---|
| **C0** | motion salience (current) | magnocellular / frog | rank keypoints by motion magnitude | cheap |
| **C1** | structural persistence | parvocellular / sustained | rank Transporter channels by **re-acquisition coherence** — consistent localization of a stable blob across a window; NOT motion, NOT trajectory smoothness | cheap |
| **C2** | self-motion coherence | microsaccades / active sensing | apply a controlled self-perturbation (read-frame jitter / action-induced parallax — a **generalized probe-wiggle**, already half-built in rung-1 effector discovery) and rank by **coherence under perturbation** | + a few probe frames |
| **C3** | hybrid (C1 ∪ C2, or +C0) | both pathways | union of structural + self-motion (+motion for fast) — magno catches fast, parvo/active catch slow | moderate |

All candidates: pixels-only on the perception path; no names/axes/counts; no per-game constant. True
state is **eval-only**, used only to bin by speed and score localization.

## The core analytical design — error-vs-entity-speed curve
The failure is **speed-dependent**, so the whole experiment is **stratified by true entity speed** (eval
yardstick). For each candidate, on each game, produce the headline figure: **per-entity localization
error vs.\ entity speed**, binned `{stationary (~0), slow, medium, fast}`. C0's curve should blow up as
speed→0 (the bug); a good candidate **flattens it** (low error even at speed 0) without raising the fast
end (no ball regression). The candidate whose curve stays under budget across ALL bins on BOTH games wins.

## STAGE 0 — build the stratified eval set (both games, eval-only labels)
- Replay Breakout + Pong episodes spanning a range of entity speeds; for every (entity, frame) record the
  true speed (eval-only) and bin it. Ensure each bin is populated, especially **stationary/slow** for the
  hard cases (Pong opponent near-stationary; Breakout paddle at rest) and **fast/bouncing** for the ball.
- Report bin counts per game/entity so the curves are well-sampled (widen data if a bin is thin).

## STAGE 0.5 — shared dedup front-end (lateral inhibition) — REQUIRED before ranking
The de-risk probe found the real blocker is **redundancy, not slow-entity weakness**: a high-salience
fast entity (the ball) captures *multiple* Transporter channels (ch0, ch4), consuming the slot budget so
the slow entity (opponent) never enters the candidate pool. No objectness score can win on a degenerate
pool. So all candidates share a **dedup** step first: **merge keypoints that track the same location**
(non-max suppression / the competition Transporter's independent channels lack; biologically, lateral
inhibition between detectors). Also drop dead channels (near-zero confidence, e.g. ch5 conf 0.007).
- **Merge radius = a discovered entity scale, NOT a game constant.** Dedup operates on the **sparse
  slot-entities only**; the dense many-entity regime (Space Invaders aliens, Pac-Man clusters) is the
  FIELD's job, not N seeded slots — so over-merge risk is bounded here but flag the scale dependence for
  the dense games.
- Sanity (eval): after dedup, the candidate pool contains one keypoint per distinct true entity (no
  double-counted ball). Report pool composition before/after dedup.

## STAGE 1 — run all candidates, score perception (the headline)
Run C0–C3 on the **deduped** pool.
For C0–C3, on both games, on the stratified set (perception only — no retraining needed; this is a
front-end swap):
- **Localization error (px) per entity, per speed bin** — the error-vs-speed curve. *The headline number*
  is the **stationary/slow-bin error** for the opponent (Pong) and paddle (Breakout): how much each
  candidate beats C0 there (e.g.\ C0 ~12px → C1 ? → C2 ?).
- **Separation MARGIN, not just rank.** Report the objectness-score gap between the slow entity and the
  best edge-noise channel (the de-risk gave opponent 0.664 vs noise 0.574 = a thin ~0.09 margin under
  C1). A correct rank with a fragile margin is not a robust win — report the margin distribution across
  the speed range and both games. This is where C2/C3 may earn their probe-frame cost (a wider margin).
- **Identity stability** (% frames the slot↔entity assignment holds) under the hard (slow) case — does the
  slow entity keep its slot or flicker/swap with edge-noise?
- **Ball no-regression guard (pre-registered):** the fast/bouncing ball bin must NOT regress vs C0
  (catches the "smoothness penalizes the bouncing ball" trap — C1 must use persistence, not smoothness).
- **Cost:** wall-clock / extra frames per candidate (C2's probe-wiggle has a latency cost; quantify it).

## STAGE 2 — downstream propagation (top 1–2 candidates only)
Confirm the perception gain is real, not cosmetic: take the best 1–2 candidates and re-measure
**G-bind** (specialization diagonal, esp.\ the opponent slot) and **G-pred** (beats CV) on Pong with that
seed. A better seed should hold or improve binding/prediction of the slow entity; report the delta vs the
C0-seeded numbers (opponent G-bind 0.89, the value the noisy seed produced).

## Pre-registered decision criterion (what the report must let grollat decide)
Rank candidates by: (1) **stationary/slow-bin error ≤ seed budget (~3px)** on BOTH games; (2) identity
stability ≥99% on the slow case; (3) **no ball regression**; (4) game-general (same code both games);
(5) cheapest among those that pass. Explicit branches to report:
- **C1 alone passes** → the sustained/structural channel suffices; adopt it (cheapest, no probe cost).
- **only C2/C3 passes** → active sensing is needed; report the probe-frame cost as the price.
- **C3 needed** → both channels are required (magno+parvo) — a clean biological finding; report it as such.
- **none reach 3px on the slow bin** → the gap is deeper than ranking; report and HOLD for a rethink.

## Output (then HOLD)
One report (`SEED_ROBUSTNESS_REPORT.md`) with: the error-vs-speed **curves** (per candidate × game), the
**stratified table** (localization error by entity × speed-bin × candidate × game), identity stability,
ball-regression check, downstream G-bind/G-pred deltas, and per-candidate cost — plus a **recommendation
matrix** against the criterion above. Do NOT adopt a candidate or start Phase 3; present the comparison
and hold for the decision.

## Guardrails
- Pixels-only perception; true state ONLY to bin by speed and score (eval). No per-game constant in any
  candidate's ranking. Same code runs both games (the portability bar).
- Pre-registered bars and the ball-no-regression guard are fixed before the run.
- Debug with short runs; this is a front-end measurement (mostly no retraining), so it's cheap — only the
  Stage-2 downstream check touches a trained model.
- A candidate that wins the slow case but regresses the ball, or needs a per-game constant, FAILS.

## Artifacts
`phase2/portability/seed_candidates.py` (C0–C3, shared) · `seed_robustness/stratified_eval.npz`
(per entity × speed-bin × candidate × game) · `seed_robustness/curves_{breakout,pong}.pdf` ·
`seed_robustness/downstream.npz` (G-bind/G-pred top candidates) · `SEED_ROBUSTNESS_REPORT.md`.
Reuses the unified engine + frozen `jepa/`; perception-only except the Stage-2 downstream check.
