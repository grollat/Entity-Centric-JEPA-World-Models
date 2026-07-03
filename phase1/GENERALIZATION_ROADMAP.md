# Generalization Roadmap — what's a CLAIM vs what's a SCAFFOLD

_Purpose: separate the general, transferable content of the entity-centric world model from the
Breakout-specific measurement fixtures, and list exactly what must be removed/changed to support
the project goal (a general world model). Written 2026-06-11, at the G2b v2.1 milestone._

## Where we are (current state)
- **Binding solved** (given a seed): position-indexed conv read, clean one-slot-per-object on
  decorrelated data.
- **Seeded-entity dynamics work**: relational predictor learns bounce interactions 2.7–12× over
  constant-velocity.
- **Unseeded-entity (bricks) dynamics — just confirmed as a FIELD**: G2b v2.1 precheck 0 passes.
  After fixing the occupancy-timing bug and the neighbor-density confound, the occupancy field
  lifts one-step collision-reversal from **frozen 0.26 → Form B 0.81** (input-injection wins; ghost
  0.03; of the collisions the pixel-only model misses, the field recovers 78%). Field lever
  **confirmed**, not retired.
- **Control arc CLOSED (honest negative):** gate 4 passed (brick collision real at rollout level);
  win-sweep shows competence; but the **aiming necessity test FAILED** — at n=84 the WM-planner
  (0.05) is indistinguishable from reactive (0.00; Fisher p=0.12). The thin n=26 read (0.12) was
  small-sample noise; the robust run reversed it. Necessity is NOT established. The entire gap is
  **long-horizon slot-precision** (oracle-model planner solves 1.00; the model's ~12px/5-step drift
  compounds to ~50px over the 22-step routed shot, so the planner ranks offsets near-randomly).
- **Precision reframed (2026-06-11) — NOT a universal wall:** open-loop precision is architecture-level,
  but its *impact on control* is task-structure-dependent. Breakout aiming is the worst case (one-shot
  ballistic, single-use target, no feedback). In a **feedback-affording game (e.g. Combat/tanks)**,
  precision becomes a **closed-loop trial-and-error calibration** problem: the model's error is in
  magnitude not sign, so it supplies the correction *direction* (aim left after missing right) while
  feedback supplies the magnitude — and "fewer trials to converge than model-free" turns precision
  into the **sample-efficiency** claim. So precision is a CROSS-GAME-phase concern, not a blocker to
  generalization. (Details in the games ladder + cross-game section below.)
- **IMMEDIATE PRIORITY (decided 2026-06-11): complete GENERALIZATION first** — climb the
  scaffold-removal ladder below, starting with the keystone (unsupervised binding). Do this BEFORE
  any cross-game / tank / precision-feedback work, and before the efficiency curve.
- **Full ordering:** working agent (done: competence + honest necessity-negative) → **GENERALIZATION
  (remove Breakout scaffolds) [NOW]** → cross-game on a complexity gradient (incl. tank, where the
  precision-feedback reframe applies) → sample-efficiency curve LAST, on the generalized architecture.

## The honest scope of what Breakout proves
NOT "a general world model." What it proves, narrowly: **the entity-centric architecture extends
from seeded point-entities (ball, paddle) to a learned, unseeded, many-and-spatial entity class
(bricks) — represented as a field, conditioned locally, carried as mutable rollout state — without
changing the core.** That is an *extensibility* result plus a set of *transferable principles*,
measured on a deterministic toy with exact ground truth. Generality lives in (a) the abstracted
principles below and (b) the *direction of travel* — the scaffold-removal ladder. Claiming more than
the current rung is the trap.

## Ingredient table — general principle vs scaffold (removal plan)

| # | Ingredient (as built) | General principle (the CLAIM) | Scaffold / Breakout-specific (to REMOVE) | Removal step |
|---|---|---|---|---|
| 1 | Conditional slot seeding (ball/paddle from true positions) | dynamic entities need input-dependent slots; seeding breaks the constant-attention collapse | seeds come from **privileged true positions** | unsupervised binding from motion (Phase C / Problem B) |
| 2 | Position-indexed local conv read | binding & dynamics are **local**: read features at the entity's location (RF < inter-entity spacing) | the read location IS the privileged seed | once slots are unsupervised, read at the **discovered** slot position |
| 3 | Brick occupancy **field, not slots** | many-and-spatial entity classes → a queried **field**, not N object-slots | grid dims & region **hard-coded** (6×8, `BL/BTOP/BW/BH`) | discover the field's support/structure from data; field = learned feature-map channel, not a hand-specified grid |
| 4 | Local 3×3 read at the ball (field query) | entity dynamics condition on the **local field neighborhood** | "the **ball** reads bricks" is wired; sample geometry fixed | **learned** cross-attention from entity slot → field cells (which entity queries which field is learned) |
| 5 | Inject field into the ball-slot predictor input (Form B) | condition entity dynamics on local context; the **relational attention routes** the interaction | injection site fixed to `BALL_SLOT`, masked to a hand-drawn region | entity↔field interaction learned relationally (GNN/NRI), not wired to a fixed slot/region |
| 6 | Mutable field rollout state + `L_occ` | the world has **persistent mutable state**; predict its changes and carry them through rollout | trained against the sim's **true** occupancy grid | self-predicted field dynamics (already the design); drop privileged true-grid supervision |
| 7 | `L_gate` (occupancy gates the bounce) | rare causal variables must be made **necessary** (decorrelation / counterfactual) | "reward a **vertical reversal**" encodes the bounce *direction* — Breakout physics | keep `L_gate` **sign-agnostic** (occupancy *changes* the prediction) or drop it; let `L_ball` + decorrelated data supply the physics |
| 8 | Decorrelated sparse-board data | learn rare causes by **removing the confound** so the model can't shortcut | sparse boards are **engineered** for coverage | general principle; in other envs, decorrelate via an exploration/coverage policy |
| 9 | Privileged true-state probes | **measurement only** | uses sim ground truth | fine to keep for *eval*; assert no leak into training |

**The single most important line to hold (#7):** if `L_gate` ever encodes the bounce *vector*, the
result stops generalizing — it becomes "we told the model the collision rule." Keep `L_gate` as a
necessity/decorrelation term; physics comes from `L_ball` on decorrelated observations (the 0.81 was
already learned *without* `L_gate`).

## The scaffold-removal ladder (ordered — earlier rungs unlock later ones)
1. **Unsupervised binding (keystone).** Replace true-position seeding (#1) with slots that emerge
   from the observation stream (motion is the proven signal here — blob-track sensor corr 0.98).
   This single removal unlocks #2, #4, #5 (positions/reads/interactions become learned, not wired).
2. **Discovered field structure (#3).** Let the "static repeated entity" class and its spatial
   support be found from data, rather than a hard-coded grid + region mask.
3. **Learned entity↔field interaction (#4, #5).** Replace the wired "ball reads 3×3 bricks" with
   learned cross-attention / relational inference over (entities, field), so *which* entity queries
   *which* field is learned.
4. **Self-supervised field dynamics (#6).** Remove the privileged true-grid target; the field's
   changes are predicted and carried, supervised only by observation.
5. **Physics from data, not loss (#7).** Make `L_gate` sign-agnostic or drop it; bounce direction
   and magnitude come from `L_ball` + decorrelation.
6. **Beyond one deterministic game.** Stochastic dynamics, multiple environments, and learned
   (not hand-defined) entity *classes* — the actual general-world-model frontier.

## Existing work to reuse (mapped to the rungs)
_Pointers, not endorsements — directions to lift mechanisms from. Descriptions are high-level._

- **Rung 1 — unsupervised / seed-then-track binding:**
  - *Slot Attention* — iterative attention that discovers object slots unsupervised.
  - *SAVi ("Conditional Object-Centric Learning from Video")* — seeds slots from a first-frame cue
    (bbox / center / **optical-flow**) then tracks; this is exactly our seed-then-maintain paradigm,
    with the seed being a cue rather than ground truth. *SAVi++*, *STEVE* scale it to harder video.
  - Motion-based object discovery — aligns with our finding that motion (not appearance) is the
    binding signal; reuse the existing blob-track sensor as the seeding cue.
- **Rung 2/3 — field representation, many entities, learned interaction structure:**
  - *Graph Network-based Simulators (GNS)* / *Interaction Networks* — learned local message passing
    over many particles/cells; the field-dynamics analogue.
  - *Neural Relational Inference (NRI)* — infers the interaction graph (which entities interact) —
    directly the "which entity queries which field, learned" step.
  - *Spatial Transformer Networks* — learned local sampling, to replace the fixed `grid_sample` read.
- **Rung 4/5 — self-supervised latent prediction & counterfactual objectives:**
  - *I-JEPA / V-JEPA* — latent predictive self-supervision (our family); the general "predict
    next latent, let physics emerge" objective that should carry the bounce instead of `L_gate`.
  - *C-SWM ("Contrastive Learning of Structured World Models")* — object-factored latent transition
    model with a **contrastive** loss; a principled, sign-agnostic replacement for `L_gate`
    (contrast present-vs-absent occupancy instead of rewarding a hand-coded reversal).
- **Rung 6 — general world models (targets / comparisons):**
  - *Dreamer (v1→v3)* — stochastic latent world model (RSSM), general across domains.
  - *IRIS* — transformer world model over discrete tokens, sample-efficient.
  - *Genie* — action-controllable world model learned from video with no hand-specified structure.
  - *MuZero* — a learned model used for planning (the control/aiming end-goal analogue).

## The generalization TARGET: apply to a DIFFERENT game (the real test)
The end goal (Geoffroy, 2026-06-11): once the scaffolds are off, **pick a different game and apply the
same architecture + recipe.** Cross-game transfer is the actual "general world model" claim; the
within-game recipe generality (bricks $\to$ english) is a down-payment.

This sets the **success criterion** for the removal ladder above: each scaffold removed is a Breakout
assumption that would otherwise block porting, so the test of "did we remove it well" is *does the
method still work on a new game*, not just *does Breakout performance survive*. Implications:
- **The keystone (unsupervised binding) is the gating blocker** — a new game exposes no true entity
  positions to seed from. Most of the ladder exists to serve this.
- **What transfers is the architecture + recipe applied fresh, NOT weights** — a new game has
  different entities; the claim is that the same de-scaffolded code + the decorrelate-cover-condition
  method learn the new game's entity dynamics.
- **Pick the next game on a gradient.** Near-neighbor first (e.g. a custom Pong — tests that the
  ball/paddle/english machinery ports, while keeping privileged eval state) $\to$ then a farther game
  or ALE Atari (new entity classes, no privileged true state — the wild test, only feasible *after*
  binding is unsupervised).
- **Decide the eval substrate:** a second custom sim keeps privileged probe labels during the transfer
  (controlled), whereas ALE is the full wild test but forfeits true-state eval (so it depends on the
  binding rung being done).
- Full ordering: working agent $\to$ generalize (remove scaffolds) $\to$ **cross-game** $\to$ efficiency.

## Games complexity ladder (one NEW demand per rung, so failures localize)
The cross-game goal is a *progression* of increasing complexity, run with the same N$\to$N+1
discipline as the Breakout arc: pick each next game so it adds exactly ONE new structural demand on
top of what already works, so a failure points at that demand and nothing else.

| rung | game | the ONE new demand it adds | carries over | honest verdict |
|---|---|---|---|---|
| 0 | Breakout | (baseline) ball/paddle/bricks, english | — | done |
| 1 | **Pong** | model an **opponent agent** (2nd paddle with a policy) | ball+paddle+english machinery, recipe | likely in reach — the relational predictor already models inter-entity dynamics |
| 1.5 | **Combat / tanks** | **feedback-loop aiming** at a **moving** opponent (shoot, observe miss, correct) + projectiles (spawning) | opponent-agent (rung 1), recipe | the precision testbed: turns the open-loop precision wall into closed-loop trial-and-error; necessity = *leading a mover* (prediction reaction can't fake), measured as **sample-efficiency** (model-based converges in fewer shots than model-free). Use CV for the straight projectile (model is *worse* than CV on straight lines), the world model for the enemy's maneuver. |
| 2 | **Space Invaders** | a field with its **own dynamics** (aliens move/shift) + **spawning** entities (bullets) | static field $\to$ dynamic field; local conditioning; recipe | partial — dynamic field extends the brick field cleanly; *entity creation* is new machinery |
| 3 | **Freeway** | **many independent movers** + a navigation/avoidance (not hitting) objective | fields/slots, local read, recipe | tests entity-count scaling + a non-collision objective |
| 4 | **Ms. Pac-Man** | structured **topology** (maze) + **multiple adversaries** + a **global-state modifier** (power pellet) | recipe, fields, multi-agent (from Pong) | harder — maze topology and global state are genuinely new |
| 5 | **Montezuma** | **object-state dependencies** (key$\to$door), long-horizon/sparse reward, gravity | everything | frontier — long-horizon credit + object-state |

**Constant across every rung (the method, = the claim):** the decorrelate-cover-condition recipe,
field-vs-slots for many-and-spatial entities, local conditioning of dynamics, frozen-core composable
modules, per-entity measurement against a baseline, cheap prechecks before long runs. The thesis is
that *these* hold as the games get harder.

**What each rung may newly require (and that's the point — each is a clean research question):** entity
creation/destruction & dynamic entity count (rung 2), predicting another agent's policy (1, 4), maze
topology / global state (4), long-horizon credit (5). The methodology ports even where the architecture
needs an extension; localize the new demand, supply coverage, condition, freeze, measure vs baseline.

## What stays (the genuinely transferable core, restated)
field-not-slots for many-and-spatial entities · local conditioning of dynamics · mutable field state
with predicted updates · make rare causes necessary by decorrelation · measure per-entity against a
baseline, read negative results as localizations. None of these are Breakout terms.
