# Claude Code — Combat: measure binding on the 11px seed BEFORE the recipe (the decisive cheap gate)

## Why (don't tighten blind, don't full-train blind)
The Combat C2 seed localizes the tanks to ~11–12px. Whether that bottlenecks **binding** is genuinely
unknown: 11px on a ~±10px-radius tank puts the seed at the entity's *edge*, so the 8px conv read
straddles tank-and-background — marginal either way. So **measure binding directly** before committing
to the full recipe train. Two outcomes: separation holds → proceed; it bottlenecks → tighten, and now
you know it was needed. This is cheaper than the recipe and it's the only thing that answers the
question.

## Scope (exactly this, nothing more)
Train the Combat **core** (binder + predictor) on the existing **C2 seed** (no tightening), then run
**G-bind with the decorrelated off-diagonal gate**. Do NOT build the conditioning/recipe modules yet —
this run only decides whether the seed is good enough to bind on.

## The gate: decorrelated SEPARATION, not diagonal (the standard gate now)
Combat has **two identical tanks** and an enemy that may **track/approach the player** → correlated
entity positions → the same confound that made Pong's diagonal hollow. So:
- **Decorrelation control:** evaluate on a policy where the two tanks move **independently** (random /
  non-tracking both tanks), so player and enemy positions are decorrelated. Add an `opp_policy`-style
  knob if one doesn't exist (mirror the Pong random-opponent eval).
- **Report the full slot×entity R² matrix** and the **separation gap** (diagonal − best off-diagonal)
  per tank, exactly as in Pong (C0 −0.849 / C1 +0.760 / C2 +0.790). The diagonal alone is meaningless
  here — two identical, possibly-correlated tanks make off-diagonal leakage the whole question.
- **Identity stability** across frames (the 81% swap-prone assignment) — report the swap rate on the
  decorrelated eval, since identical sprites are exactly where continuity tracking fails.

## Report seed precision RELATIVE to entity, not absolute px (the cross-game fix)
Absolute px doesn't compare across games (Pong's 2px ball vs Combat's 20px tank). Report, per entity:
- seed error / **entity extent** (tank bbox), and seed error / **conv-patch width** (~8px).
- This is the number that says whether 11px is "fine for a big tank" or "at the edge." Fold it into the
  seed-robustness gate so future games are judged on the relative budget, not raw px.

## Decision rule (pre-committed)
- **Separation gap clearly positive** (both tanks cleanly bound, low off-diagonal, swap rate low) ⇒
  the 11px seed is good enough → **proceed to the Combat recipe**. The seed work was unnecessary.
- **Separation bottlenecks** (off-diagonal high / gap small / tanks entangled) ⇒ **tighten the seed —
  GAME-AGNOSTIC ONLY** (see Do NOT), then re-run this gate. The tightening then becomes a result.

## Do NOT
- Do NOT tighten the seed with game-specific hacks — no "key on the hull," no editing the renderer /
  barrel weight. Those smuggle Combat knowledge back in and violate the no-per-game-constants rule.
- Permissible (game-agnostic) tightening, only if the gate fails: **fewer keypoints** (force each to
  cover a whole object, not the rotating barrel — the object-vs-part fix), **temporal smoothing** of
  the keypoint (the barrel time-averages to the hull center — but flag the translation-lag tradeoff),
  or a **pose-aware effector** signal (action → pose change, not just displacement).
- Do NOT judge binding on the diagonal or on correlated (tracking) play — decorrelated off-diagonal only.
- Do NOT build the recipe modules in this run.

## Record these three localizations (Combat is the ladder working — don't paper over them)
1. **Seed budget is entity-size-relative** — report the relative metric above; add it to the gate.
2. **Agency = action→displacement is too narrow for rotating agents** — Combat's ⅔-turn actions drop
   effector detection to 81%; the general form is action→**pose** change, which exposes that the
   representation carries **no orientation**. Note it as a representation gap, not a Combat quirk.
3. **Transporter tracks parts, not objects** — the keypoint chases the barrel; the game-agnostic fixes
   are fewer-K or a segmentation front-end. Record as a cross-game perception finding.

## Persist
`phase2/results/combat_gbind.npz`: full slot×entity R² matrix (decorrelated), separation gap per tank,
identity-swap rate, seed error absolute AND relative-to-extent / relative-to-patch per tank. Update
`SEED_ROBUSTNESS_REPORT.md` with a Combat section and the decision.

## Transferable result this gate banks
Either "the 11px seed binds cleanly on big entities (seed budget is size-relative, decorrelated
separation positive) → recipe proceeds," or "binding is seed-limited → here is the game-agnostic fix,
which is itself a cross-game perception result." Both are honest; neither builds a 30-minute recipe on
an unmeasured foundation.
