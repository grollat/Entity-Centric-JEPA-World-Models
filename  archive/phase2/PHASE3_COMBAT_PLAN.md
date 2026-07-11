# Phase 3 — Combat: portability to a THIRD game, with the new stressors

Same bar as Phase 2: the frozen architecture + recipe learns Combat with **zero game-specific model/training
code** — only capacity numbers + game-general mechanisms. The seed is **C2** (configurable, `SEED_MODE`), and
the **decorrelated separation gate is now standard** (any continuant must pass it, not just post a diagonal).

## Status
- ✅ **Combat sim** in the unified engine (`sim/combat.py`, registered `GAMES['combat']`). Two tanks (player
  effector + enemy AI at standoff) move in 2D and fire shells; deterministic, renders distinctly (tanks 200,
  shells 255). Verified: variable entity count 2→5, shots hit/miss, seed-sensitive.
- ⬜ everything below (the portability test) — not started.

## The NEW stressors (why Combat is a real third test, not a relabel)
1. **VARIABLE ENTITY COUNT (headline).** Shells spawn on FIRE and despawn on hit/wall/timeout → `info()`
   returns 2..5 entities. This breaks the Pong/Breakout "fixed entity count = n_dynamic" assumption. The open
   architectural question: fixed `num_slots` vs a changing entity set — slots must tolerate **empty** (no
   shell) and **overflow** (more shells than slots), and the seed must (de)allocate a slot to a shell as it
   appears/vanishes. This is the deepest Phase-3 problem and likely needs a slot-(de)allocation policy
   (seed top-N present entities; unused slots bind nothing; identity re-acquired per frame).
2. **2D effector** — both axes action-driven (Breakout x-only, Pong y-only). `num_actions=6` (NOOP/FIRE/UP/
   DOWN/LEFT/RIGHT) — a config, like n_dynamic. The 2D-action-correlation effector detector already handles
   any axis, so this should port; verify.
3. **Projectiles** — fast linear movers with NO persistence (spawn/despawn). The predictor must handle
   entities that appear and vanish, not just persistent continuants.
4. **Two firing agents** — enemy = a second agent AND a projectile source.

## Decorrelation for the separation gate (richer than Pong)
Combat has MORE correlated entities, so the gate needs a real decorrelation config (add to CombatCore as an
eval-only knob + register in `separation_gate.DECORRELATED_FACTORY['combat']`):
- enemy tracks the player → `opp_policy='random'` (random-walk enemy), as Pong.
- shells AIM at a target → shell position correlates with the target → fire in a RANDOM direction for the
  decorrelation eval (not aimed), so shell-pos ⊥ tank-pos.
- player decorrelates under random actions (already).
Only with all three independent is the tank/shell/opponent separation gap meaningful.

## Plan (mirrors Phase 2, gated by the variable-count solution)
0. **Data + Transporter(combat)** — generate Combat episodes (random+duel mix); train the Transporter on
   Combat pixels (K large enough for ≤5 entities, e.g. K=8); eval keypoint localization per entity type.
1. **Seed at variable count** — extend `SeedCandidates` selection to N = number of PRESENT salient entities
   (cap at num_slots); test identity stability as shells come and go. (This is the new-mechanism work; keep
   it game-general — "bind the present movers", no shell/tank naming.)
2. **G-seed / G-bind / G-pred / G-field** — same gates; G-field trivially inert (no field). G-bind MUST use
   the standard decorrelated separation gate (tank/opponent/shell all SEPARATED, not just localized).
3. **Ledger** — every forced change logged; the test = "would this same code train Space Invaders?" The
   variable-count solution is the row that matters most (it generalizes to bullets/aliens/etc.).

## Guardrails (unchanged)
Pixels-only model/training path; true state eval-only. Architecture FROZEN — run phase-1 regression if
`models.py` is ever touched. Debug with short (~1000–1500-step) runs; long run only once the recipe is locked.
The separation gate is mandatory for every continuant claim.

## STATUS (2026-06-16) — Combat is BLOCKED at the seed; recommend pivot to Space Invaders
The Combat recipe was never reached: four cheap probes (all in `SEED_ROBUSTNESS_REPORT.md` / `LEDGER.md`) show
Combat compounds blockers that do NOT share one root cause, so no single fix unblocks it:
- **Seed localization** — keypoint 1.25–1.86× patch (barrel-part tracking + maze clutter); centroid/EMA refinements
  refuted; motion-coherence localizes MOVERS well (0.38× patch) but **regresses still/slow objects** (can't
  localize a stopped tank) → needs motion⊕appearance fusion + a real tracker.
- **Agency** (rotate-in-place effector) — action→(translation,curl) banked & general (no-regression-safe), but the
  Combat lift is seed-noisy and **agency is independently motion-SNR-limited at 5px** (true ceiling only 0.082,
  decoupled from localization) — fixing localization does NOT fix it.
- **Identity** — swap improves with motion+persistence (53%→20%), the one metric that follows localization.
- **Binding** — never retrained (cheap-convergence gate blocked it; do not retrain on a non-adoptable seed).
**Decision:** stop compounding Combat's stacked blockers. Take **Space Invaders** as the cleaner path to the N=3
generalization headline — larger sprites, no rotation, an appearance detector that already works — then revisit
Combat only if the harder perception (fusion + tracking) is independently motivated.

## BUILD-1 attempted the fix (2026-06-17) — LOCALIZATION solved, IDENTITY is the residual; gate FAIL
Built the fused motion⊕appearance localizer (`fused_seed.py`, consistency selection + vel-scaled gate) + a real
multi-object tracker (CV-predict, gated Hungarian, spawn/kill = variable count, coast). Result: per-frame
localization SOLVED (tank 0.37×/opp 0.48× patch; still/slow no-regression restored — Pong paddle 0.2px) but the
binder's STABLE per-episode slot identity FAILS (2/8 episodes clean; identical crossing tanks + clutter-spawned
spurious movers churn the fixed-slot identity). Separation gate after a frozen-arch retrain: BOTH tanks ENTANGLED
(tank gap +0.13, opp −0.09). The residual is robust multi-object IDENTITY of indistinguishable targets — a
research problem, not a tuning gap (four principled tracker fixes cut swap-through-crossing 53→35%, not solved).
Confirms the pivot: **Space Invaders** (distinct, non-crossing entities) for N=3. Full record in
`SEED_ROBUSTNESS_REPORT.md` (Combat build-1) + `LEDGER.md` rows 7–8.

## BUILD-2 (orientation-agency identity) — BUILT & FAILED decisive test (2026-06-17)
Pursued the in-thesis identity fix (anchor the player by rotation-agency: the tank whose Δθ tracks my actions).
Rotation IS observable (shape-moment Δθ↔action +0.55 at 5px, beats flow-curl ~7×); needs motion-mask + a measured
2× foveation (sweep: barrel-vector dead, moments wins, 2× is the knee). Built Stage-1 (2× foveated motion-masked Δθ
descriptor → player-anchored slots → crossing-exit re-ID). **Decisive crossing-survival test FAILS:** re-assignment
66% at decorrelated crossing-exits (vs 56% baseline, bar 75%), ~chance vs a tracking enemy; longer windows worse;
binder NOT retrained. Residual: **observability ≠ identity** — a +0.55 per-frame agency correlation (~70%
separability ceiling) is too weak for reliable per-crossing re-ID of indistinguishable tanks. THIRD confirmation the
identical-object identity blocker is irreducible (needs learned appearance embeddings, out of thesis scope).
`COMBAT_ROTATION_OBSERVABILITY_REPORT.md`, `COMBAT_FOVEATION_SWEEP_REPORT.md`, `LEDGER.md` row 9. **Pivot to Space
Invaders for N=3 is now decisive.**

## SWAP-COST REFRAME (2026-06-17) — identity was NEVER load-bearing; REDUNDANCY revives Combat
The "re-ID failed the 75% bar" verdict judged the wrong objective. The consumer is the ROLLOUT, not the identity
label. Measured: scene prediction is EXACTLY permutation-equivariant (residual 0.0000 — attention core + action at
one slot), so a swap costs **zero** for scene prediction by construction; swap-vs-oracle rollout gap ≈0 at all
horizons, transient, recovers. ⇒ identity-swap does NOT prevent predicting/playing the scene. The in-thesis solve
is **REDUNDANCY** (soft P(slot=player), action routed by belief, label-invariant prediction, agency recovery), not
appearance re-ID. Honest caveat: the current predictor under-uses the action (trained on the 56%-correct seed →
ignores agency; true-action≈NOOP), so soft-routing must be paired with a retrain so the model can learn the
player's response. `results/combat_swap_cost.npz`, `LEDGER.md`. **Decision point: build the redundancy mechanism
(in-thesis, scales to many-slot future) OR still take Space Invaders for the quick N=3 — the swap blocker is
dissolved either way.**

## BUILD-3 (redundancy: soft identity + belief-routed action) — MECHANISM BUILT, agency-use NOT demonstrated (off-ramp)
Built soft `route` action injection (backward-compatible, phase-1 safe: route=one-hot ≡ effector_slot) + belief
P(slot=player) from observed agency (max-P 0.66) + retrain. DECISIVE position-space agency-use gate UNMEASURABLE:
combat seed-bound slots are low-variance (ss 0.001–0.006) → ill-conditioned slot→position readout → rollout blows up
(2000–6000px); true-position binding is fine (1.6–10.6px). Slot-space proxy: belief-routing ≈ hard-routing (~30%
action-use each) — soft routing didn't improve agency. Verdict = the pre-registered off-ramp: a deeper
action-conditioning/REPRESENTATION problem (rotate-in-place ~0 position effect + small noisy translation +
low-variance slots), NOT a redundancy failure. Mechanism banked (swap-tolerance correct, perm-equivariance stands).
**After 5 Combat builds the N=3 headline is best served by Space Invaders; Combat's action-conditioning/state-code is
a deliberate research item.** `combat_redundancy.py`, `LEDGER.md` row 10.

## BUILD-4 (orientation in the slot STATE, pose-aware) — readout FIXED, agency gate FAILS; Combat arc CLOSED
Injected a foveated motion-masked moment tensor o into the slot (`bind_cond(ori=)`, phase-1-safe). WIN: slot
batch-variance 0.001→0.20 → fixes the readout ill-conditioning / rollout blowup; o-readout beats CV (perceives
orientation). FAIL (decisive gate): action does NOT drive Δθ in-model (orientation-pred TRUE≈NOOP 0.160 vs 0.161).
Residual isolated across 6 builds: perception ✓, identity ✓ (dissolved), readout ✓ (pose-state) — the floor is
AGENCY-LEARNING from a low-SNR action effect (rotate-in-place of a 5px sprite). LAW: agency-conditioning is learnable
only when the action's observable effect is high-SNR. **DECISIVE: Space Invaders for N=3** (translating effector =
high-SNR agency, distinct entities = no identity wall). Combat agency-conditioning = deferred research.
`combat_orientation_state.py`, `LEDGER.md` row 11.

## BUILD-5 (isolate the agency floor) — REVERSES build-4: NOT observability; agency is LEARNABLE
Build-4's "observability floor" was a WINDOWING bug — the moment support (frame-diff bbox) dropped the barrel during
translation. Fix = proto-object region-grow (object-based attention: locate w/ seed, delimit by contour-bounded
similar-intensity component = whole figure incl. barrel). Then: barrel-vec tracks heading 4–5° (vs build-4 20°);
per-STEP action→Δθ = +0.59 (moments axis, SNR 23×) ⇒ learnable, not a 5px floor; oracle-routed retrain on the clean
read → orientation-pred true 0.131 < NOOP 0.225 → AGENCY LEARNED. Floor was the broken window + the 66% belief-routing
dilution — both tractable; sprite bump NOT licensed. **Combat REVIVED as tractable. Next (build-6): proto-object read
+ STRONGER belief, re-gate WITHOUT oracle.** `combat_agency_floor.py`, `LEDGER.md` row 12, `results/combat_agency_floor*.npz`.

## GAME FIX + BUILD-6 (agency end-to-end, no oracle) — GATE PASSES
Fixed the barrel-out-of-frame sim bug (clamp centre to full barrel reach + margin; 0/4800 border touches; sim tests
pass) — on fixed geometry the read sharpens (barrel-vec 2°, per-step +0.90). Build-6 deployed proto-object read +
SOFT belief (no oracle), retrained, re-gated: orientation-pred TRUE 0.159 ≪ NOOP 0.281 (margin 0.122 ≈ oracle 0.094)
⇒ COMBAT AGENCY END-TO-END IN-THESIS. Nuances: belief 97% at true positions / 50% at seed slots (tracker identity
66%, accurate on turn frames → pass); predictor uses action but doesn't yet beat CV on absolute orientation. Residual
= tracker IDENTITY (last factor; scene-cost ~0; clean-read belief re-ID is the sharpener). Layers: perception ✓,
identity-for-scene ✓, readout ✓, agency ✓. REMAINING: capstone decorrelated separation/rollout gate on the e2e
model. `combat_agency_endtoend.py`, `entity_jepa_combat_e2e.pt`, `LEDGER.md` rows 13–14.

## CAPSTONE (full scene gate) — does NOT close Combat; agency gate was necessary, not sufficient
(A) separation still ENTANGLED (slot→tank gap +0.06 / opp +0.11, need ≥0.30); (B) scene rollout poor + belief-dependent
(60 vs 78px); (C) orientation does NOT beat CV even at turn-onset (0.345 vs 0.343). Build-6's narrow agency PASS
(true<NOOP) didn't survive the full scene tests. Combat NOT the bound N=3 — limited by tracker IDENTITY (66%) +
prediction QUALITY (orientation≈CV, slot-precision ceiling); neither observability. Options: build-7 belief-driven
re-ID on the clean 97% cue, and/or attack prediction-quality; or Space Invaders for a clean N=3.
`combat_capstone.py`, `results/combat_capstone.npz`.
