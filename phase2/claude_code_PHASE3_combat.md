# Claude Code — Phase 3: Combat / tanks (spawning + feedback aiming)

> Next rung after Pong. Reuses the unified multi-game engine (Part A) and the frozen Phase-1
> architecture + recipe. The bar is unchanged: **zero game-specific model/training code**; every
> accommodation is a game-general mechanism a later game reuses verbatim. Game-specific code only in
> probing/eval. Debug with ~1000--1500-step runs; long runs only for the final (the efficiency lesson).

## Why Combat
It adds, on top of Pong's opponent agent, exactly two new structural demands:
1. **Entity spawning/destruction** — projectiles fire and disappear; the number of entities varies in
   time. This is the first test of a *dynamic entity count*.
2. **Feedback-loop aiming at a mover** — the precision concern, but in the regime where it becomes
   *sample-efficiency*, solved by the entity-centric **target-mark** mechanism (below), not open-loop
   precision. (grollat: don't chase accuracy; make the aim-point an entity and roll out from it.)
The field is again inert (no static field) — so G-field is the same inert check as Pong.

## PART A — add Combat to the engine (game plug-in only)
In `phase2/sim/` (the unified engine), add `combat.py` implementing `GameCore` + the generic `info()`
schema: entities = {2 tanks (one action-driven = effector, one opponent with a policy), + projectiles
(0..N, spawned on a fire action, despawn on hit/timeout)}, `field=None`, score/lives/done. Deterministic,
replayable; extend the determinism/replay gate to cover Combat (incl. spawn/despawn reproducibility).
The shared renderer draws whatever `info()` lists (tanks + live projectiles) — no per-game render code.
New action: a **fire** action alongside move (still a discrete action set; the action vocabulary is a
config, not logic).

## PART B — port the frozen pipeline (the four gates, as for Pong)
`jepa/` frozen as source; only capacity numbers + the recipe's weights are new. Every forced core edit is
a logged portability finding. Retrain the architecture on Combat.
- **G-seed:** the game-general `EntitySeed` localizes tanks + projectiles; effector = max
  action-correlation (the action-driven tank), others by salience. Report identity stability +
  per-entity px error. (Projectiles are fast small movers — expect them found by motion salience.)
- **G-bind:** specialization diagonal at the new (variable) entity count.
- **G-pred:** beats CV on the non-trivial dynamics — the **opponent tank's maneuver** (carried from Pong)
  and **projectile flight** (CV is a *good* baseline for straight projectiles, so the win must be on the
  maneuvering tank, not the bullet — state this explicitly, per the precision-reframe note).
- **G-field:** inert (`‖corr‖=0`, functional Δ=0) — Combat has no static field. Same gate as Pong.

## PART C — the NEW demands (the actual phase-3 result)
### G-spawn — dynamic entity count via spare-slot binding
`n_dynamic` is a **capacity** set to cover the busiest moment (e.g. 2 tanks + a few in-flight
projectiles). The test: when a projectile spawns, a **spare slot binds it** (salience-ranked seed +
keypoint tracking); when it despawns, the slot frees. Measure: (a) spawn-bind latency (frames from
appearance to a slot localizing it ≤ a few), (b) no identity theft (a spawn doesn't steal the
ball/tank slots), (c) graceful overflow (more projectiles than capacity → least-salient dropped, not a
crash). **Pre-registered:** a newly-spawned projectile is bound by a spare slot within ~3 frames in
≥90% of spawns, with tank/opponent slots stable. This is the genuinely new machinery; report it honestly
(it may need the rung-1 temporal-persistence trick for the brief-lived projectiles).

### Target-mark aiming — precision as a short rollout + feedback (the sidestep)
Make the **aim-point a perceptual entity**: render a target marker (a reticle the agent controls) into the
frame so it is bound as its own slot like any entity. Aiming is then: place the marker, **roll the model
a SHORT horizon from the marker** (not a 22-step ballistic shot from the shooter), score predicted
intercept of the moving opponent, fire, **observe the miss, correct the marker** (closed-loop). Measure
the **sample-efficiency** form: model-based aiming converges to a hit in **fewer shots** than a
model-free baseline (the model supplies the correction *direction*; feedback supplies magnitude). This is
the precision-as-sample-efficiency claim made concrete; do NOT measure open-loop one-shot accuracy.
Pre-registered: model-based < model-free in shots-to-hit on a moving target, at a robust n.
(Marker-as-entity is game-general: any aiming game can render a controllable reticle; it adds no Combat
assumption to the model.)

## Verdict / scope
Report: the ledger (core lines changed, target ~0), the four gates, G-spawn, and the target-mark
sample-efficiency result. Honest scope: Combat tests spawning + feedback aiming on toy renders with
privileged eval; it does not yet claim richer perception or no-true-state (Section 2). The CV-beats on
straight projectiles is expected and not claimed as a win — the win is the maneuvering opponent + the
closed-loop aiming efficiency.

## Guardrails
- One engine, game plug-in only; `jepa/` frozen as source; every core edit logged.
- Game-general everywhere on the model path: discovered effector (incl.\ the fire action routed to the
  effector), salience-ranked spare-slot spawning, marker-as-entity aiming — each must be reusable by
  Space Invaders / Pac-Man unchanged.
- Same gates/criteria as prior phases; no easier bars. Privileged state eval-only; pixels-only model path.
- HOLD at the verdict before Phase 4 (Space Invaders).

## Artifacts
`phase2/sim/combat.py` + extended determinism gate · `phase3/portability/{LEDGER,REPORT}.md` ·
`phase3/results/g_{seed,bind,pred,field,spawn}.npz`, `phase3/results/aim_efficiency.npz` ·
reuse `jepa/` unchanged. New training = the architecture retrained on Combat.
