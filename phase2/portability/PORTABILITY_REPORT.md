# Part B — Portability report: the frozen entity-JEPA learns Pong

**Claim.** The Phase-1 entity-centric JEPA *architecture + recipe* (`phase1/jepa/`, frozen as source) learns a
second, structurally different game — **Pong** — with no game-specific code on the model/training path. Weights
are retrained on Pong; the architecture is unchanged. The model sees pixels only; true state is eval-only.

**The bar (grollat's constraint).** Every accommodation must be a **game-general mechanism** that works
unchanged for a very different game (Space Invaders, Combat). Zero game-specific steps in the model/training
path; game-specific code only in probing/testing. So the real test of each "fix" is: *would this same code
train Space Invaders with no edit?*

## What had to change (the whole ledger) — and why each is game-general
See `LEDGER.md` for the table. Summary: accommodating Pong required **no new game-specific model/training
code** — only (a) capacity *numbers* (`n_dynamic=3`, `num_slots=5`) and (b) replacing Breakout-specific
*seed/eval heuristics* with game-general ones a future game reuses verbatim:
- **Seed** is now `EntitySeed`: effector = the keypoint whose 2D displacement is most predictable from the
  action (any axis); other slots ranked by motion salience; identity by keypoint tracking. No names, no axis,
  no fixed count. (Replaces Breakout's x-axis / 2-entity / named-paddle seed.)
- **Action** attaches to the **discovered effector slot** (slot 0), not a named paddle slot.
- **Per-slot rate** φ is pixels-derived (seed-keypoint displacement), over all dynamic slots — no true state,
  no privileged slot in the loss.
- **Field** machinery: untouched. Pong has no field, and the rung-3 gated coupling self-disables (below).

## Gates (pre-registered; true state is eval-only, used only in the probing phase)

| gate | what it tests | result |
|---|---|---|
| **G-seed** | game-general seed localizes the entities; effector found without an axis assumption | effector-detect **100%**; slot↔entity **100% stable**; paddle 0.5 / ball 3.5 / opponent 3.8 px |
| **G-bind** | binder specializes slots to entities at the configured capacity | paddle R² **1.000** · ball **0.973** · opponent **0.886** (mean 0.953) |
| **G-pred** | predictor beats constant-velocity (slot-space, readout-free); the opponent (non-effector mover) is modeled | **paddle 0.30× CV** (effector beaten 3×) · **opponent 0.94×** (tracking modeled) · ball ties on coasting but **beats CV at bounces 0.78×** |
| **G-field** | the field-coupling module is inert on a fieldless game | ‖corr‖=0, functional routing=0 — **inert by construction** (gate(0)=0) |

### Why each gate matters for *generalization* (not just "Pong trained")
- **Pong is a real port, not a relabel**: the effector moves on a **new axis** (vertical), and there is a
  **tracking opponent** — a non-action entity whose motion must be modeled from dynamics. G-pred shows the
  opponent IS modeled (beats CV), which Breakout never tested.
- **The field result is the strongest portability statement for that subsystem**: the *same* gated-coupling
  module, on a game with no field, contributes *exactly* zero — it does not need per-game removal. The
  `gate(0)=0` inductive bias is what makes it port.

## Honest methodology notes (the two catches)
1. **Scale collapse hidden by binding-R².** A first run drove the slot norm to ~0 (std 0.002) while binding
   R² stayed high (info survives on the low-norm manifold) — but **prediction through the readout blew up**
   (1662px). Caught by the within-slot-std metric + the prediction test; fixed by using the recipe's *real*
   anti-collapse weights (lam_recon=50, motion_weight=500, …). Lesson: prediction-through-readout is the
   sensitive collapse test, not on-manifold decode.
2. **Action broadcast swamped the effector.** Broadcasting the action diluted it and the action embedding
   overwhelmed the low-norm effector slot (paddle 277px). Fixed by routing action to the *discovered* effector
   slot — game-general, since the effector is discovered, not named.

## Carried-over open item (honest cross-game finding)
Position-space decoding of **predicted** slots is **readout-limited**: a tiny slot-space prediction error
(paddle 0.010) decodes to a large position swing because the slot→position readout is ill-conditioned (worst
on a constant axis). The binding is excellent (G-bind R² 0.95) and the dynamics are right in slot space
(G-pred), but predicted-slot→position **precision over rollout** is the bottleneck — the SAME slot-precision /
rollout-fidelity ceiling that Phase-1 flagged as its deferred deepest blocker. It **ports to Pong**: the
architecture's strengths (binding, slot-space dynamics, field-inertness) and its one known limitation both
generalize. This is the right next target for either phase.

## Verdict
The frozen entity-JEPA architecture+recipe learns Pong with **zero game-specific model/training code** — only
capacity numbers, the recipe's own weights, and game-general seed + action→discovered-effector routing. All
four gates pass. Pong is a genuine port (new effector axis + a tracking opponent that Breakout never tested),
and the seed/action/field mechanisms are reused verbatim by a much-different future game.

## Reproduce
```
python -m portability.transporter_pong --train     # game-general keypoints on Pong pixels
python -m portability.recipe_pong --train          # frozen architecture + recipe, retrained on Pong
python -m portability.g_seed                        # G-seed
python -m portability.g_bind                        # G-bind
python -m portability.g_pred                        # G-pred
python -m portability.g_field                       # G-field
```
Artifacts: `portability/{transporter_pong,entity_jepa_pong}.pt`, `results/g_{seed,bind,pred,field}.npz`.
