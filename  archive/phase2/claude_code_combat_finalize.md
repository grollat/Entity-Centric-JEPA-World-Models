# Claude Code — Combat: fix the seed (game-agnostic), re-gate, then finalize the recipe

## Where this stands (bank the prior result first)
The decisive cheap gate already ran and **FAILED — seed-limited** (`results/combat_gbind.npz`,
`SEED_ROBUSTNESS_REPORT.md` COMBAT section). On decorrelated play both tanks came out **entangled**
(tank-slot decodes the opponent 0.524 > the tank 0.434; gaps −0.090 / +0.137; swap 9.7%). Root cause is
localization, not the binder: the Transporter keypoint **chases the rotating barrel (a part), not the
object**, so seed error is 16.6px / 38.2px = **2.08× / 4.77× the 8px conv patch** — the binder reads the
wrong location, so binding cannot work. Pre-committed decision: **tighten the seed, GAME-AGNOSTIC ONLY,
then re-run the gate; do NOT build the recipe on this seed.** This prompt does exactly that, then — only
if the re-gate passes — finalizes the recipe.

First, confirm the prior result is recorded as the official Phase-3 prior (it is, in
SEED_ROBUSTNESS_REPORT). Keep `combat_gbind.npz` as the **pre-fix baseline** for the before/after.

## Stage 1 — Fix the seed (object centroid, not salient part), then re-gate (tanks-only, clean comparison)

Keep Stage 1 at **n_dynamic=2 (tanks only)**, same setup as the failed gate, so the comparison is
controlled — the only thing that changed is the seed. Do NOT add shells yet (that's Stage 2).

The fix must target the measured failure: the keypoint sits on the highest-salience **part** (barrel
peak) instead of the **whole-object centroid**. Game-agnostic levers (no Combat naming, no renderer
edits — each must work verbatim on Space Invaders):
- **Whole-object centroid, not part-peak** — read the keypoint as the **intensity centroid of the local
  blob** (spatial-softmax over a *blurred/pooled* heatmap), so a protruding rotating part doesn't pull
  the point off the hull. This is the primary fix.
- **Fewer / clustered keypoints** — force one keypoint to cover a whole object (cluster co-moving
  keypoints to their centroid) rather than letting a spare key land on the barrel.
- **Temporal smoothing** — the barrel time-averages to the hull center; smooth the keypoint over a short
  window. **Flag the translation-lag tradeoff** (a smoothed key lags a fast mover) and report it, don't
  hide it.
Pick by measurement, not taste: the winner is whichever brings **seed err / conv-patch < 1** for BOTH
tanks with the least lag. Do not hand-tune to Combat.

**Re-gate (identical to the failed gate, decorrelated):**
- Decorrelated eval (independent enemy, `opp_policy='random'`) — the standard separation gate, not the
  diagonal.
- Report the **relative budget** (seed err / conv-patch AND / entity-extent) per tank — this is the
  number that failed; it must drop under 1× patch.
- Full slot×entity R² matrix, **separation gap** per tank, **identity-swap rate**. Before/after vs the
  banked pre-fix baseline.

**Stage-1 decision (pre-committed):**
- **Seed under budget AND separation gap clearly positive for both tanks (swap low)** ⇒ the seed fix
  works → proceed to Stage 2. The fix is a banked cross-game perception result (part→object).
- **Still over budget / still entangled** ⇒ do NOT proceed. The next game-agnostic lever is a
  **segmentation-lite front-end** (group keypoints into objects before seeding); report that the
  spatial-softmax/clustering fix was insufficient and stop for review. Do NOT force the recipe.

## Stage 2 — Finalize the recipe (ONLY if Stage 1 passes): add variable count, train, four gates

Now bring in the headline Phase-3 stressor and the full deployed path.
1. **Variable entity count (the headline mechanism).** Shells spawn on FIRE / despawn on hit-wall-timeout
   ⇒ `info()` returns 2..5 entities. Implement **game-general slot (de)allocation**: seed the top-N
   *present* salient movers (cap at num_slots), unused slots bind nothing (tolerate empty), identity
   re-acquired per frame as entities appear/vanish. No shell/tank naming — "bind the present movers."
   This is the row in the ledger that matters most (it generalizes to bullets/aliens).
2. **Train the Combat recipe** with the frozen architecture + recipe weights (lam_recon=50, lam_var=25,
   lam_rate=25, motion_weight=500, lam_incr=25 — game-general, the anti-collapse force; the Pong
   scale-collapse lesson). **Cheap precheck first** (~1000–1500 steps) to confirm no scale collapse
   (within-slot std healthy, prediction-through-readout sane), THEN the locked longer run.
3. **All four gates, on the full entity set (tanks + shells), decorrelated separation mandatory:**
   - **G-seed** — effector by action→displacement (expect ~81% from the rotating-agent finding; if you
     add the **action→pose** effector lever, report the lift — but action→pose is the game-agnostic
     option, not a Combat patch). Per-entity relative localization.
   - **G-bind** — standard **decorrelated separation gate** (tank / opponent / **shell** all SEPARATED,
     not just localized). Shells decorrelated by firing in a RANDOM direction (shell-pos ⊥ tank-pos).
   - **G-pred** — beats CV; must handle **spawn/despawn** entities (appear-and-vanish), not just
     persistent continuants. Report slot-space L2 vs CV per entity type.
   - **G-field** — trivially inert (no field); confirm functional routing ≈ 0 by construction.
4. **Ledger** — log every forced change in `portability/LEDGER.md` against the bar: **would this same
   code train Space Invaders with no edit?** The seed fix and the variable-count allocation are the rows
   that matter; a Combat-specific hack FAILS the bar.

## Do NOT
- No game-specific seed hacks (no "key on the hull", no renderer/barrel edits, no naming). Game-agnostic
  levers only; each must work verbatim on Space Invaders.
- Do NOT build the recipe on a seed that's still over budget — Stage 2 is gated on Stage 1 passing.
- Judge binding on the **decorrelated separation gap**, never the diagonal or correlated/tracking play.
- Per-entity, not pooled. Cheap precheck before the long run (scale-collapse / prediction-through-readout
  is the sensitive test, not on-manifold decode).
- Architecture stays FROZEN — run the phase-1 regression if `models.py` is ever touched.

## Persist
- `results/combat_gbind_fixed.npz`: post-fix slot×entity R², separation gap, swap rate, relative budget
  per tank, before/after vs the pre-fix baseline; which seed lever won + its measured lag.
- `results/combat_gates.npz` (Stage 2): G-seed/G-bind/G-pred/G-field on the full entity set, decorrelated
  separation per entity type (tank/opponent/shell), variable-count allocation behavior (empty/overflow).
- `portability/entity_jepa_combat.pt` retrained; update `SEED_ROBUSTNESS_REPORT.md` (Combat re-gate),
  `LEDGER.md` (forced-change rows), `STATUS.md` / `PHASE3_COMBAT_PLAN.md` (status).

## Transferable result
Either **Combat ports** — the frozen recipe learns a THIRD game (variable entity count, 2D effector,
spawn/despawn projectiles) with zero game-specific model/training code, after a game-agnostic
**part→object** seed fix that future games reuse verbatim — or a clean localization at the **next**
honest blocker (segmentation front-end, or the no-orientation representation gap), banked with evidence
rather than papered over. Both close the Combat rung honestly; neither builds the recipe on a seed that
reads the wrong location.
