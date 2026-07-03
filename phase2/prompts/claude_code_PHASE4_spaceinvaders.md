# Claude Code — PHASE 4: Space Invaders (goal-directed foveal attention over a field)

## Goal
Port the **full stack** — learned perception (Phase 0) → slot-JEPA world model → closed-loop planning
(Phase 3) — to **Space Invaders**, with **zero game-specific code on the model path**, and grow the one
capability this game forces. Deliverable: a BFO scorecard, cross-game transfer numbers, and a playable
controller — or a precisely banked reason a component didn't port.

## Status (done — do not redo)
- **Stage 0 — sim:** `phase2/sim/space_invaders.py` (registered, zero model-path changes): ship +
  LEFT/RIGHT/FIRE, a 4×6 lockstep alien formation (translate / step-down / speed-up on depletion), bombs,
  one bullet, 3 bunker shields. A dodging policy wins ~69% with real variance.
- **Stage 1 headline (from data):** the formation **cannot be N slots** — it overflows the budget (24–44
  movers vs 8; 9% covered) — and continuants bind zero-shot (ship 100%, bullet 100%). So the formation is a
  **field**, not 40 entities. Banked in `phase4/PHASE4_REPORT.md`.

## The forced capability (refined): goal-directed foveal attention over a field
Space Invaders forces the architecture to grow **goal-directed foveal attention**: humans never represent 40
invaders as individuals — they **foveate the 1–2 aliens the current objective cares about** (the one above
the ship to shoot, the bomb about to hit) and perceive the rest as **peripheral gist**. The representation is
a hybrid:
- **A coarse FIELD for the formation's gist** — collective position, extent, distance-to-bottom, speed-up.
  (Periphery = ensemble statistics; reuse the gated-coupling field $\rho$, generalized from Breakout's
  *static* brick-field to a *moving* one.)
- **A few goal-foveated entity SLOTS** — full-resolution slots **dynamically allocated to the task-relevant
  aliens** by the objective (the target; the nearest incoming bomb). This is **top-down** attention (driven by
  the plan), not bottom-up saliency.

**Why this is the right primitive (the deep reason — state it in the report).** The aliens are identical, so
per-alien identity is **non-corrigible** (the loop-corrigibility law) — you cannot reliably track "alien #37."
Goal-directed focus **resolves this instead of fighting it**: you don't attend a *label*, you attend a
**role defined by task geometry** ("the one above my ship now," "the nearest descending bomb"), which is
perfectly well-defined among identical objects. **For identical-object scenes, attention-by-objective is the
correct primitive and identity-by-tracking is the wrong one** — Phase 4 is where the architecture learns this.
This also activates the deferred **gaze/attention policy (M4)**: Space Invaders is the game that motivates it,
and because focus is driven by the objective, perception is now coupled to planning (active inference — attend
what I intend to act on).

---

## STAGE 1 (finish) — the foveal hybrid (cheapest-first)
- **Held-out retrain of the front-end** (M1 + proposer + associator; pose OFF — axis-aligned). Fix the
  zero-shot bomb under-detection (0%) with the **existing motion$\cup$chroma coverage loss + per-region
  normalization** (the cheap-entity / R5 law from Combat — a small bomb must count as much as a big alien).
  Do NOT invent a new detector.
- **The coarse field:** represent the formation as a moving occupancy field. *Cheapest precheck first* — does
  the static brick-field $\rho$-coupling track a **translating** occupancy with just a position offset, or does
  it need a dynamic extension? Build the field as a **motion-generalization of $\rho$**, not a bespoke
  formation module.
- **The foveated slots:** allocate a small fixed budget of slots (e.g. 2–3) to objective-defined roles.
  **Heuristic-first:** foveate "the alien above the ship" + "the nearest incoming bomb" (roles, not a hand-coded
  row index), test the hybrid, *then* replace the rule with a **learned attention policy (M4)** keyed on the
  value/plan. Keep it a **closed loop** (focus set from the current objective, applied to the next frame's
  read — not instantaneous circularity).
**Gate 1:** ship/bullet/bombs bind cleanly (continuants ENCODED, bombs now covered); the coarse field decodes
+ translates coherently; the foveated slots reliably land on the objective-relevant alien/bomb. Verify the
**mis-focus** rate (attention selecting the wrong entity) is low — it's load-bearing for Stage 3.

## STAGE 2 — World model: field collective dynamics + foveated slots
No game-specific model code. Test that the slot-JEPA predicts:
- **Formation collective motion** from the field — coordinated translate/step-down and the speed-up as it
  depletes (the field's dynamics, the new test vs Breakout's static field).
- **The foveated slots** roll forward as ordinary entities (the target's position, the bomb's fall), and the
  bullet$\to$alien / bomb$\to$shield / bomb$\to$ship interactions as counterfactual couplings.
**Gate 2:** predictor beats CV on the formation step and the projectile collisions; the moving field tracks
the formation; closed-game no-regression holds (Breakout/Pong/Combat unaffected).

## STAGE 3 — Value + closed-loop controller (and it drives the focus)
Apply the Phase-3 recipe: a win-probability $V(s)$ (stop-grad TD; exploratory data so $V$ sees losing states),
then the **optimistic closed-loop controller** (no per-step rollout): align under the foveated target, fire up,
**dodge** the foveated bomb, re-deciding each frame from the observed state. Vertical aiming **sidesteps the
precision wall entirely**, so this should be a cleaner planning game than Combat. Crucially, **the objective
drives the focus** (Stage 1's attention policy) — the planner and the fovea form one loop: the plan says what
matters, the fovea brings it into full resolution, the plan acts.
**Gate 3:** the closed-loop policy plays a winning game (clears formation / survives) well above a reactive
floor; report win-rate, fires%, got-hit, and the mis-focus rate's effect on play.

## BFO scorecard (per game; note the changed semantics)
- **Continuants:** ship, each projectile population, shields, and the **foveated aliens** — but a foveated
  alien's *presence* now means **currently attended**, not spawned/alive (state this explicitly). The
  formation as a whole is a **field** (occupancy decode), not 40 continuant rows.
- **Qualities:** ship/projectile position, formation extent + distance-to-bottom, shield occupancy.
- **Occurrents (validated by ROLLOUT, not single-frame decode):** alien destroyed, player hit, formation
  step-down, shield erosion.
- **Participations:** bullet+alien→destroy; bomb+shield→erode; bomb+ship→lose.

## Anti-scaffold discipline (non-negotiable)
- Zero game-specific code on the model path. Only the sim and the value's terminal win/lose are game-specific.
- Focus selection keys on **objective-defined roles / a learned policy**, never a hand-coded row index.
- Pose OFF (axis-aligned) — degenerate, not removed. No per-alien identity (non-corrigible + unnecessary).
- Cheapest-first: the bomb-coverage and moving-field prechecks gate the build; heuristic focus before learned.

## Persist
`phase4/` (reads phase0/1/2 infra, no forking) + update `PHASE4_REPORT.md` (the foveal-hybrid representation,
the bomb-coverage fix, the moving-field result, the attention policy + mis-focus rate, the BFO scorecard, the
play result). Update `LEDGER.md`, `RESEARCH_PLAN.md`, memory. The headline: the games ladder's second forced
capability is **goal-directed foveal attention over a field** — the general way the architecture handles
many-identical-entity scenes without per-object identity, transferable beyond Space Invaders.
