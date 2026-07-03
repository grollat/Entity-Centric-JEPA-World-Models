# Combat build-1 — status brief (2026-06-17)

*Self-contained for brainstorming. One-line status: **localization solved, identity is the wall — the
binding/separation gate FAILS** on telling two identical tanks apart through crossings.*

## Project context (for an agent coming in cold)
We are building a general, entity-centric **JEPA world model**. The architecture: a CNN encoder → a
**position-indexed binder** (each "slot" reads features by bilinearly sampling a ~3×3 patch of the conv
map at a coordinate the seed provides) → a relational predictor. The thesis is *generalization*: the same
frozen architecture + training recipe should learn a new game with **zero game-specific model/training
code** — only capacity numbers and game-general mechanisms. A hard rule: no game-specific knowledge in the
model path (no "tank = pixel value 200", no maze masking) — only priors grounded in how the world is
organized (object persistence, motion grouping, agency, locality).

Status of the games ladder: **Breakout** and **Pong** pass all gates (binding, dynamics, recipe). Combat
(tanks) is the third game and the hard one.

The decisive test is the **binding / separation gate**: on *decorrelated* play (entities made
independent), each entity's slot must decode *its own* position and not a neighbour's — scored as a
**separation gap** = (own-entity R²) − (best other-entity R²). Positive = bound/separated; ≤0 = entangled.
For two identical tanks this is the whole game, because identity can't come from appearance.

## What Combat throws that Pong/Breakout don't
1. **Two identical agents** (player + enemy tank) that cross each other — appearance can't disambiguate.
2. **Maze clutter** — high-contrast static walls a 5px tank sits inside.
3. **Rotation** — tanks turn in place; most actions rotate, not translate.
4. **Variable entity count** — shells spawn on FIRE, despawn on hit (2..5 entities).
5. **5px sprites** — very few pixels per entity → low SNR for motion/flow estimates.

## Build-1: what was built
A **fused motion⊕appearance localizer + a real multi-object tracker** (`phase2/portability/fused_seed.py`).
- **Motion channel (magnocellular):** Farnebäck dense optical flow → adaptive magnitude threshold →
  connected components → motion-weighted centroid. Clutter-immune (static walls don't move).
- **Appearance channel (parvocellular):** Transporter self-supervised keypoints (spatial-softmax).
- **Fusion by channel-consistency** (not motion-energy): per track, trust the appearance keypoint where it
  agrees with the track's constant-velocity prediction (clean, sub-pixel); else fall back to the motion
  centroid (clutter rejects the inconsistent barrel/wall keypoint). Gate scales with speed (Mahalanobis-
  like).
- **Tracker:** constant-velocity prediction + gated greedy/Hungarian association + EMA velocity; spawn on
  new movers / kill on despawn (= the variable-count slot allocator); coast/persist through brief loss
  (standstill, crossing).

## Results
**Localization — SOLVED (under the 1× conv-patch ≈ 8px budget, movers AND still):**
| entity | moving | still | baseline |
|---|---|---|---|
| tank | 0.37× | 0.39× | 1.25× |
| opponent | 0.48× | 0.63× | 1.72× |

Track position error 11.8px → **3.5px**.

**No-regression on closed games — RESTORED.** The fix that mattered: replacing the original *motion-energy*
fusion selector (which measurably regressed clean-game movers) with the *channel-consistency* selector.
Pong paddle 2.9 → **0.2px**, Breakout paddle 0.2px, opponent 0.4px. *Caveat:* Pong fast ball 3.8 vs 1.7px
(correlated-entity correspondence, a closed game).

**Binding / separation gate — FAILS.** The binder consumes `seed_positions` (two **stable per-episode slot
identities**), not per-frame detections. Only **2/8 episodes** put both tank slots under budget; the rest
land a slot **40–66px** off. Two identical crossing tanks + clutter-spawned spurious "mover" tracks churn
the fixed-slot identity. After a frozen-architecture retrain on these seeds: **separation gap opponent
−0.09 (entangled), tank +0.13 (marginal)** → gate FAIL.

## The residual, named precisely
**Localization ≠ correspondence.** We can now put a clean coordinate on each tank every frame. The blocker
is **robust multi-object identity of *indistinguishable* targets through crossings** — the appearance
re-ID / multi-object-tracking (MOT) problem. Four principled tracker fixes cut swap-through-crossing
53% → 35% but did not close it, because **velocity continuity alone can't disambiguate identical objects**
when their trajectories cross — there is no cue to tell them apart at the crossing.

**Process lesson (banked):** always validate the *exact* output the consumer eats. A forgiving proxy
(`tracks()`, per-frame nearest, 2.9px) looked fine while the real consumer (`seed_positions`, stable slots,
40–66px) was failing. The proxy masked the failure.

## The convergence (why this is treated as the core, not a tuning gap)
Four independent probes now point at the same thing as Combat's irreducible difficulty — **identical-object
identity**:
1. original binding gate — entangled;
2. agency/rotation probe — effector ID stuck ≈ chance for two tanks;
3. segmentation-convergence test — localization improved, identity did not follow;
4. this full build — localization solved, identity still fails.

## Options already on the table for the identity blocker (so you don't re-derive)
- **Agency as a tie-breaker (strong for n=2):** for *two* tanks you only need to tag *one*. A reliable
  player-tag (action→(translation, curl) — already banked as a general mechanism, weak at 5px but works as
  an anchor) makes the enemy "the other one." Converts a 2-way chance problem to a 1-anchor problem.
- **Kalman filter** replacing constant-velocity + heuristic gate → principled Mahalanobis gating, handles
  maneuvers.
- **Global / multi-frame association** (min-cost-flow / Viterbi over the track graph) → resolves crossings
  with the whole trajectory, not the local prediction.
- **Feature-coherence appearance channel** (DINO-*principle*, lightweight — group encoder patches by
  self-supervised feature similarity; NOT a pretrained ViT, which is sub-patch at 5px) → better still-object
  localization, but does **not** solve identical-instance identity.
- **Adaptive read-layer** (already built): if a seed is good but separation still fails, force the tank read
  to the shallow φ1 layer (RF 8 < inter-tank spacing) — the receptive-field binding condition.
- **(Heavier)** SAVi-style temporal slot propagation (learned tracker) — but reintroduces iterative-
  attention smearing we deliberately avoided, and still swaps on identical objects.
- **Scope it as a measured limit** (honest last resort): report where identical-agent separation floors,
  the way the open-loop precision limit was scoped — rather than a game-specific hack (which voids the
  generalization claim).

## The decision fork
**(a) Pivot the ladder to Space Invaders for the N=3 generalization result.** Visually distinct,
non-crossing entities → identity is trivial and the appearance detector already localizes them; it also
finally tests the variable-count + moving-field demands cleanly. Combat's identity becomes a deliberate,
separate research item. *Both the build agent and the reviewer lean (a).*

**(b) Treat identical-object re-ID as its own research build for Combat now** — pursue the option tree
above (agency anchor + Kalman/global association the most promising), accepting it's an MOT research problem,
not a tuning gap.

## What's banked / where
`fused_seed.py`, `combat_fused_precheck.py`, `combat_gbind_fused.py`; `results/combat_fused_localizer.npz`,
`results/combat_gbind_fused.npz`; verdicts in `SEED_ROBUSTNESS_REPORT.md`, `LEDGER.md` (rows 7–8),
`PHASE3_COMBAT_PLAN.md`. General results that survive regardless of the fork: the channel-consistency fused
localizer, the tracker-as-variable-count-allocator, and agency = action→(translation, curl).

## Open questions to brainstorm
1. For two identical agents, is *any* game-general cue available at a crossing besides motion continuity
   (e.g. the agency/action correlation as a per-track descriptor)? Is one anchor enough for n=2?
2. Does identical-object re-ID belong in scope for a *generalization* thesis at all, or is it a perception
   sub-problem better proven on its own and assumed for the world-model claim?
3. Is the right next rung the one that *advances the thesis* (N=3 via a clean game) or the one that *hardens
   perception* (MOT)? They are different goals.
