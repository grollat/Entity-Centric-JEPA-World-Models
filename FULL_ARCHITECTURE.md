# FULL ARCHITECTURE — the single canonical implementation (anti-fork charter)

`full_architecture/` holds the ONE implementation of the entire stack. Every game runs the **same code**, differing
ONLY in its config `(sim, action set, reward)`. Any capability validated in any phase must live here and survive —
**capabilities are additive, never dropped.** A standing non-regression (`full_architecture/nonreg.py`) re-runs across
all games on every architecture change, so a fork or a dropped capability shows up immediately.

## Why this exists — the unification debt Phase 5 exposed
The world model silently **forked** across phases:
- **Breakout (phase 1)** built an explicit **field module** (`phase1/jepa/residual_field.py` `ResidualCoupling`;
  occupancy 0.998, ablation-verified load-bearing) to separate a dense static field (bricks) from movers. Ported to
  `phase2/portability/g_field.py` `GeomCoupling` and proven **inert on fieldless games** (Pong: gate(0)=0).
- **Space Invaders (`phase4/si_world.py`)** DROPPED it — SI's background is empty, so it "wasn't needed."
- **Pac-Man (`phase5/pac_world.py`)** copied `si_world.py` verbatim → **failed** on its dense wall+pellet field
  (P5.0 BFO: continuant decode R²≈0, rollout loses to CV). The dropped capability was exactly the fix.
- Parallel drops: the **orientation channel** (Combat's M2 pose) was omitted from the generic controller state until
  the FA-precursor fix; **M1 magno/parvo** feeds the detector but not the world-model **binder**.

⇒ the Phase-4 "generalizes across the ladder" claim was resting on *four different architectures*. FA ends that.

## Authoritative module list = the reference PDFs (code ↔ docs sync)
The spec IS `paper/perceptor_reference.tex` (Parts I–II) + `paper/planner_reference.tex` (Part III). Every module
they describe must exist in `full_architecture/`; any capability added to code is added to the docs (recompiled) in
the same pass. **FA.1 completeness check** — every doc module ↦ a code component; a doc module with no code home is a
silently-dropped capability:

| # | doc module (§) | current code home | status on the UNIFIED world-model / planner path |
|---|---|---|---|
| P1 | M1 colour opponency — magno/parvo (§colour) | `phase0/m1_opponency.py` | ⚠ feeds the DETECTOR only; **binder reads raw grayscale, not M1** |
| P2 | The proposer (dense sub-pixel keypoints + presence + appearance `e`) | `phase0/proposer.py`, `train_proposer.py` | ✓ used (per-game checkpoints) |
| P3 | M2 foveal pose / orientation (shape-moment, additive) | `phase0/foveal.py`, `portability/combat_orientation_state.py`, `perceived_state._heading` | ✅ on the WM (`ori_head=True`, all games) AND on the NO-ORACLE controller state — `perceived_state._heading` is an anisotropy-gated full-360 barrel read (θ=0 on round effectors, heading on the elongated tank). **Combat-heading fix (FA.2.5, 2026-07-03):** the perceived controller now carries a pixels-only effector heading, the Section-1 channel that carried Combat 8%→58% on the oracle state; without it the perceived Combat controller was heading-blind. Honest scope: the 84-px barrel read fires on ~half the frames (partial/noisy) — a quality lever. |
| P4 | **Learned associator (identity over time)** — Sinkhorn/Hungarian, cumulative-motion field-reject, contrastive re-id | `phase0/associator.py`, `train_associator.py` | ⚠ **implemented, NOT on any current WM path** (silently dropped) |
| P5 | **Predictive-coding residual loop** `ε=Φ−g(ẑ)` (binder reads ε, not pixels) | fragmented: `phase0/stage_3a.py` (surprise), `phase4/si_gate35.py` (genuine predictive ε), `phase4/si_recruit.py` (masked-diff proxy) | ◐ **not folded; binder reads raw pixels, not ε** |
| P6 | Foveal attention (magno periphery + parvo fovea recovery) | `phase0/foveal.py`, `phase4/si_frontend.py` | ◐ pieces exist, not one closed loop |
| W1 | Conditional binder (position-indexed bilinear read) | `phase1/jepa/models.py` `EntityJEPA.bind_cond` | ✓ used — but over **raw grayscale** (should be M1+ε) |
| W2 | Relational predictor (dynamics) | `EntityJEPA.predictor` | ✓ used |
| W3 | Gated coupling / **FIELD MODULE** (`ρ=O⊕pose`) | `phase1/jepa/residual_field.py`, `phase2/portability/g_field.py` | ⚠ **DROPPED from SI/pacman WM** — the primary fork |
| W4 | Readout + MPC + BFO scorecard | `phase4/si_bfo.py`, `si_world_eval.py`, `phase5/pac_world_eval.py` | ✓ used |
| A1 | Win-probability value on perceived slots (§value) | `phase4/si_perceived_value.py` | ✓ used |
| A2 | Counterfactual short-horizon reward objective (§objective) | `phase4/si_cf_perceived.py` | ✓ used |
| A3 | Learned multi-channel value (mixture-of-experts) (§multichannel) | `phase4/si_multichannel.py` | ✓ used |
| A4 | Optimistic AWR policy at action-matched horizons (§policy) | `phase4/si_policy.py`, `nonreg_allgames.py` (orientation-complete state) | ✓ used |

**The 5 unification gaps (silently dropped / off the unified path):** W3 field module (SI/pacman), P4 associator, P5
predictive-coding ε (binder should read ε, not pixels), P1 M1-on-binder, P3 orientation-on-WM. FA.1 folds all in.

## Module AUDIT — reinstate only what was VALIDATED (the additive rule, corrected)
The rule is **"no *validated* capability is silently dropped," NOT "re-implement everything."** Resurrecting a failed
capability is as bad as dropping a working one. Per-module verdicts (drive FA.1):
- 🟢 **reinstate as working:** M1 colour opponency · the **field module** (RUNG-2 closed, pixels-only, ENCODED+USED —
  ⚠ deferred *write/erase rollout-fidelity* caveat, which Pac-Man pellet-eating RE-EXPOSES) · perceived value V **MC only**.
- 🟡 **reinstate WITH scope:** proposer (sub-pixel yes; spurious on static structure until the field path cleans it) ·
  associator (**feed-forward re-id ONLY; `ẑ`→association is a proven regression; identity-through-crossing NOT solved**) ·
  predictive-coding ε-loop (the *true* `ε=Φ−g(ẑ)` preserves binding + **cancels the field** — NOT the masked-motion SI
  surprise; **preserve-first only, must not drive identity**) · M2 orientation (pixel READ + efference head yes;
  orientation-in-WM-state buys prediction nothing) · efference (mechanism yes, prediction-quality unproven) ·
  counterfactual objective (signal yes; **de-scaffold candidate enumeration from oracle → proposer detections**) ·
  multi-channel value (controller yes; the **horizon** is the lever, not "emergent disentanglement") · AWR
  (**multi-channel/horizon-truncated variant ONLY** — one-step scalar AWR was a 0% fail).
- 🔴 **do NOT reinstate — document as OPEN PROBLEMS, not modules:** perceived **velocity decode** (22%, shelved) ·
  **value-equivalent rollout** (representation-not-dynamics on SI; deferred to a genuine-motion game) · **perceived-TD
  value** (collapses) · **identity-through-crossing re-ID** (open wall) · **`ẑ`→association**.

**⚠ Per-game SEED is a FAILED unification target — do NOT unify it.** The `FusedFrontEnd` one-seed-for-all attempt
flunked Breakout binding (+0.49 vs +1.00); the **per-game seed was retained**. FA unifies the world model + field
module + planner (safe); the perception SEED stays **per-game** unless a fresh test says otherwise. (`config.role_slots`
is a per-game seed; identity-free role binding sidesteps the 🔴 ghost-identity wall.)

## Canonical component map (fold ALL of these in; no per-game copies)
```
 sensory frame
   │
   ▼  PERCEPTION  (full_architecture/perception.py)
   • M1 colour opponency — magno (motion) / parvo (appearance) split
   • proposer — keypoint detection on the M1 channels
   • foveal parvo-recovery · M2 orientation/pose head (shape-moment)
   │
   ▼  FIELD / SLOT SEPARATION  (standing infra — the piece SI dropped)
   • dense static field (bricks / walls / pellet grid) → OCCUPANCY FIELD channel (parvo/occupancy)
   • movers → SLOTS bound from the MAGNO/motion channel
   • field module = ResidualCoupling/GeomCoupling; inert (gate 0) on black-background games
   │
   ▼  WORLD MODEL  (full_architecture/world_model.py)
   • EntityJEPA binder (position-indexed read over the M1 CHANNELS, not raw grayscale)
   • relational predictor + action-conditioned binding (efference) + orientation head where needed
   │
   ▼  PLANNER  (full_architecture/planner.py)
   • perceived value V · counterfactual short-horizon reward objective
   • learned multi-channel value (mixture-of-reward-experts) + horizon-truncated AWR policy
   • orientation-complete generic state (effector heading + per-slot relative bearing)
   │
   ▼  action
```
**Per-game config = ONLY** `(sim, action set, reward)` — `full_architecture/config.py`. No game name may appear on
the model path except in the config (grep-enforced).

## FA.0 BASELINE (current, still-forked code — the bar FA.2 must meet or beat)
Controller non-reg (`phase4/nonreg_allgames.py`, 2026-07-01) + world-model BFO continuants (per-phase scorecards):

| game | field module? | WM continuant R² (BFO) | occurrent+ AUC | occurrent− AUC | controller WIN% (vs random) |
|---|---|---|---|---|---|
| pong | no (fieldless — OK) | (phase-2 card) | — | 1.00 | 100% (0%) |
| breakout | **yes** (residual_field) | 0.998 occ (phase-1) | 0.99 | 1.00 | 100% (12%) |
| combat | ported, not on WM path | (phase-2 card) | 0.86 | 0.95 | 58% (25%) |
| space_invaders | **no (DROPPED)** | 0.99 (ship, si_bfo) | 0.87 | 0.99 | 75% (28%) |
| pacman | **no (DROPPED)** → FAILS | **≈0** (P5.0 RED) | (P5.1) | (P5.1) | (P5.3) |

`field_module_present` reads **no** for the entire SI-lineage — the smoking gun. SI's continuants still decode (empty
background), but Pac-Man's dense field breaks binding without the module. FA.1 reinstates it as standing infra.

## FA.2 RESULT (2026-07-02, audit-corrected 2026-07-03) — all 4 games retrained through the ONE unified architecture
One `full_architecture/world_model.py` (M1 4-ch binder `[L,RG,BY,magno]` + M2 orientation read + efference `ori_head`
+ **W3 field module coupled on EVERY game** via `_bind_field`) retrained. Honest, discriminating scorecard (the
first cut passed on a weak bar — continuant-R²-only — and hid the dynamics; corrected per the FA.2 AUDIT below):

| game | slot-std | continuant R² (⚠ ORACLE-seed) | rollout vs CV: overall | **@junction (the test)** | effector agency | field? | BFO |
|---|---|---|---|---|---|---|---|
| pong | 0.47 | 1.00 / 1.00 | 2.3 / 0.0 (loses) | **6.4 / 17.4 ✓ beats CV** | 0.95 ✓ | ✓ | PASS |
| breakout | 1.24 | 1.00 / 1.00 | 4.0 / 3.4 (loses) | **5.7 / 13.7 ✓ beats CV** | 0.94 ✓ | ✓ | PASS |
| combat | 2.07 | 1.00 / 1.00 | 3.8 / 0.8 (loses) | **9.5 / 37.7 ✓ beats CV** | 0.17 ✗ (rotation-dom.) | ✓ | PASS |
| space_invaders | 1.35 | 1.00 / 1.00 | 3.7 / 0.0 (loses) | **5.1 / 10.0 ✓ beats CV** | 0.99 ✓ | ✓ | PASS |

**What's real:** slot-std healthy everywhere (≫ 0.067 collapse); the WM beats constant-velocity **at direction
changes** (the discriminating dynamics test) on all four; agency strong (0.94–0.99) except Combat (0.17, expected —
Combat's effector acts on Δθ not Δposition). **What's NOT yet proven (⇒ FA.2.5):** (1) continuant R²=1.00 is an
**oracle-seed** clean-BG ceiling — binding is seeded from `config.role_slots` (reads `g.info()`), so it does NOT
prove perceived-seed binding; the same binder gives R²≈0 on Pac-Man's dense field. (2) The `NONREG_SCORECARD.md`
WIN% (pong 100 / breakout 100 / combat 58 / SI 75) came from the OLD `nonreg_allgames.gstate()` = **oracle entity
slots**, NOT the unified world model, and `field_module?` there was a hardcoded dict — that scorecard validated the
CONTROLLER, not the unification. grep: only game name off `config.py` = the pacman data-gen selector in `_heur`
(episode collection, not the model path). Not yet folded: P5 ε loop, P4 associator (both 🟡). Artifacts:
`BFO_SCORECARD_<game>.md`, checkpoints `wm_<game>.pt`.

## FA.3 — Pac-Man rejoins the unified architecture: PASS (2026-07-03)
Trained the unified world model on Pac-Man (no fork — same `world_model.py`) and ran the BFO. **The dense-field
latent collapse is fixed:** on the old forked `pac_world.py` the continuant decode was **R²≈0** (position washed
out — the genuine collapse); on the unified arch it decodes at **R² 0.99** (effector + movers, ~1.8px) and the model
beats CV @junction (8.1 vs 12.9). What fixed it: M1 colour (yellow Pac-Man vs coloured ghosts vs blue walls) + the
distinct **round** sprite + M2 + the **dense occupancy field** (`_field_grid`) carrying the maze walls + pellets.
slot-std is low (0.11) — an honestly-reported *quiet* latent — but the DIRECT collapse test (does position decode?)
passes, so the eval gate now fails only on the pathological signature (low variance AND position fails to decode).
Effector agency is low (0.04) because maze walls block actions (not a rotation game) — reported, not hidden.
Pac-Man is now genuinely ROUND (a filled-circle renderer primitive `_disc` with a mouth facing its motion), which
also strengthens perception (a distinct effector shape) — addresses `OPEN_POINTS` OP-1. **Caveat:** this BFO is
ORACLE-seed; the full perceived-seed Pac-Man (FA.2.5-style) needs a Pac-Man proposer (not yet trained) — future work.
Snapshot + play GIF: `phase5/results/nonreg_snapshot/2026-07-03/`.

## FA.2.5 — the NO-ORACLE controller, end-to-end: PASS (2026-07-03)
Built the perception-only deployed path: `perception.py` (proposer on M1) + `perceived_state.py` (effector by
agency = EntitySeed's action→disp R²; movers by salience; velocity = per-channel keypoint finite-diff; effector
heading by an anisotropy-gated M2 barrel read) + `perceived_controller.py` (same multi-channel-value + horizon-AWR
code as the oracle non-reg; deployed play picks actions ONLY from `policy(perceived_state)`). **The oracle rule
(grollat):** `g.info` is a DATA-GENERATION tool only — it may pick the demonstration TEACHER's actions and label the
reward during collection; once an episode is recorded, the value/policy learn from the PERCEIVED state and the
deployed agent is perception-only (`g.info` then appears only in the eval-only `win()` scorer). Random-action data
trains the world model fine but leaves the planner no competent action to imitate — hence the teacher.

Result (`NONREG_PERCEIVED.md`, fair horizons ≤2000 steps, ADAPT win metrics = directly comparable to oracle):

| game | PERCEIVED WIN% | random | oracle-state | beats random? | n |
|---|---|---|---|---|---|
| pong | 21% | 0% | 100% | ✅ | 24 |
| breakout | 100% | 17% | 100% | ✅ (matches oracle) | 24 |
| combat | **28%** | **23%** | 58% | ✗ **AT PARITY** (+5pp, SE≈6.2pp — not significant) | **100** |
| space_invaders | 62% | 17% | 75% | ✅ (near oracle) | 24 |

**PASS on 3/4; Combat AT PARITY — root cause is BROAD perception precision (two hypotheses tested + refuted).**
Combat was re-run at **n=100** (grollat — don't rest the close on one episode): perceived 28% vs random 23% is
within noise (+5pp, ~6.2pp SE). Diagnosed carefully (2026-07-03), and my first two hypotheses were BOTH refuted by
experiment:
- **H1 "teacher quality"** — the ADAPT `combat_heur` IS a weak stationary FIRE-spammer (97% FIRE / 0% drive, 0.12%
  reward density, 55% oracle-aim win). Built a competent teacher (lead + close + timed-fire, **82% win**, drives
  instead of spamming) + more episodes (150) + longer horizon (1800, since Combat is a first-to-one-hit DUEL).
  Result: perceived **got WORSE, 18%** — the competent teacher's play is heading/position-CONDITIONED, and the
  deployed perceived state can't reproduce those features, so the policy drives blindly. A simple heading-robust
  teacher (fire-spam) transfers better than a competent heading-dependent one.
- **H2 "perceived heading"** — oracle-heading diagnostic (perceived state + TRUE θ, competent teacher): still
  **18%**. Injecting the true heading did NOT rescue it.
- ⇒ the gap between "oracle heading only" (18%) and "**full oracle state** 58%" is everything ELSE: precise
  enemy/shell **position + velocity** in a fast, precise duel. **Combat's no-oracle limit is broad perception
  precision, not one feature** — the same Combat hard case that recurs through the whole project (small rotating
  tanks, fast shells, maze clutter). It is the honest OPEN item; no combat teacher override is wired into the
  standing non-reg (the parity number stands). SI's aliens-as-field + dense field pays off (62% vs 17%, near oracle
  75%); breakout matches oracle. (A separate mistaken run (v2) used RANDOM data-gen → ~random: the planner only
  learns what the teacher demonstrates — but a competent teacher only helps if the deployed perception can express
  what it conditions on.)
- **H4 "port Phase-3's motion field-reject"** (grollat: Phase 3 hit the same spurious-static-detection issue) — it
  was NOT ported (`perceived_state` selected movers by `presence>0.5` only, so static maze keypoints leaked in as the
  red rings on the walls). Ported it **constant-free** (rank movers by motion salience = net displacement, no
  threshold; drop the presence gate) — FAILED the standing non-reg (pong 21→0%, SI 62→37%, Combat unchanged),
  reverted. ROOT: the unified proposer's **presence is INVERTED on Combat** (static maze corners ~1.0, real movers
  0.09–0.33) — any presence gate drops Combat's movers, but dropping it fills the presence-informative games' spare
  slots with noise. ⇒ the real Combat fix is a **better detector** (retrain the proposer so movers score high
  presence), or a data-driven active-slot selector — NOT a mover-selection heuristic.

## FA.2.5 STEP 1 (2026-07-03) — perceived-seed de-risk BEFORE building the controller path
Cheapest-first test (`perceived_seed_probe.py`, `PERCEIVED_SEED_PROBE.md`): can the PROPOSER's detections (no
oracle) localize each game's role entities? Hungarian-matched to an eval-only groundtruth within 8px:

| game | recall / coverage | precision | median err | verdict |
|---|---|---|---|---|
| pong | 0.99 | 0.97 | 1.8px | ✅ perceived seed ≈ oracle — ready for no-oracle binding |
| breakout | 0.98 | 0.40 | 2.4px | ◐ full recall, but spurious kp on the static brick field → the FIELD PATH must suppress them (🟡 proposer caveat) |
| combat | 0.88 | 0.64 | 2.2px | ◐ workable recall; moderate precision |
| space_invaders | see below | — | — | ✅ threats covered — my first probe MIS-SCORED it (strict 1-1 over all entities incl. aliens) |

**SI FIX LANDED (2026-07-03) — aliens→field + a general dense occupancy grid, retrained all 4, no regression.**
`config.role_slots` SI is now NS=3 (ship+bomb+bullet slots; aliens dropped from slots). `world_model.py` gained a
GENERAL dense-occupancy field read (`_field_grid`, a fixed 6×6 grid of conv1-residual readers → a global occupancy
summary injected into every slot, zero-init ⇒ inert at start; carries bricks/walls/aliens/pellets alike — the
canonical OCCUPANCY FIELD channel, and the mechanism FA.3/Pac-Man needs). Retrained all 4 + non-reg: every game
still BFO-PASS, beats CV @junction, `field_module? ✓`; SI holds with aliens-as-field (slot-std 1.14, continuant R²
1.00 on ship+bomb+bullet, agency 0.99, junction 21/60 vs CV). Controller WIN% unchanged (pong 100/breakout
100/combat 58/SI 75) — but ⚠ still ORACLE `gstate()`, so FA.2.5 (perceived controller) is still the real gate.
Snapshots: `phaseN/results/nonreg_snapshot/2026-07-03/`.

**SI correction (2026-07-03, grollat: "SI was working before — check how").** My strict-Hungarian-over-all-entities
probe scored 0.46 — WRONG for SI. The validated phase-4 front-end (`si_frontend.coverage_by_type`) scores per-ROLE
with aliens as a **FIELD** (foveal-attention-over-a-field), coverage-style. Real numbers (`proposer_si.pt`): **bomb
88% · bullet 95%** (the threats the controller reacts to — well covered) · **alien 37% (FIELD — low is OK by
design)** · ship 34% under PASSIVE data (a still ship = val 255, no motion/chroma → detectable under active play /
efference). ⇒ SI perceived seed IS viable. The real fix is a **config bug**: unified `config.role_slots` lists SI
as 4 alien SLOTS (NS=7); the validated design is **ship+bomb+bullet as slots, the alien formation as occupancy
FIELD** — exactly what the W3 field module (already wired) carries. Fix SI's config to aliens-as-field before the
no-oracle run. ⇒ NO game is walled at perception; the FA.2.5 work is (a) role→slot assignment via the validated
`EntitySeed` (effector-by-agency, movers-by-salience, no oracle), (b) the field path for static structure /
aliens, (c) active-play/efference for the effector. Then wire the perceived seed through binder→WM→controller.

## FA.2 AUDIT (2026-07-02) — why the first cut was a weak-bar pass, and what FA.2.5 must fix
- **The scorecard gated only on continuant R² + slot-std** and omitted rollout. Continuant R²=1.00 is a clean-
  background CEILING (position-conditioned binding → position trivially recoverable when the entity dominates the
  patch). The discriminating metric is **rollout-vs-CV**; overall the model loses to CV (CV is near-oracle on
  coasting frames), and only wins **@junction**. FIXED: rollout-vs-CV (overall + junction) + agency are now IN the
  scorecard and gated (`world_model_eval.py`).
- **Two systems were conflated.** The WIN% used oracle `gstate()`, not the unified WM; `field_module?` was a
  hardcoded dict. ⇒ **FA.2.5** unifies the controller and runs the whole ladder **no-oracle, end-to-end**
  (proposer detections → binder seed → WM → multi-channel value → AWR controller → action), the real hard gate.

## Standing process (durable outcome)
1. `full_architecture/` always holds the latest full architecture; every improvement folds in here.
2. Every architecture change re-runs `full_architecture/nonreg.py` across all games **before it is done** — a fork /
   dropped capability surfaces as a regression vs this baseline.
3. Snapshot the per-game scorecard + a play GIF into each phase's `phaseN/results/nonreg_snapshot/<date>/`, tagged
   with the architecture version. Phases are snapshotted from the unification date forward (no reverse-snapshotting).

## Build status (gated — cheapest-first, stop at first red)
- **FA.0** baseline + this charter — ✅ done.
- **FA.1** unify into `full_architecture/` (field module on the WM path, M1-channel binding, orientation-complete) — ✅ done.
- **FA.2** retrain all 4 games through it + BFO — ◐ done but AUDIT-corrected (2026-07-03): the WM trains, slot-std
  healthy, beats CV @junction; but continuants are ORACLE-seed and the WIN% was oracle-gstate, so unification is
  NOT yet proven end-to-end. Scorecard now gates honestly (rollout-vs-CV + agency).
- **FA.2.5** (HARD GATE) the NO-ORACLE, controller-connected, end-to-end non-reg — ◐ PASS on 3/4 (2026-07-03).
  Deployed path is perception-only (proposer → perceived state → value/AWR → action; `g.info` only in the eval-only
  scorer). pong 21/0, breakout 100/17, SI 62/17 clearly beat random; **Combat AT PARITY at n=100 (28 vs 23, not
  significant)** — the perceived heading is only partial at 84px, and Combat is heading-critical. Oracle used ONLY to
  generate the demonstration data. Open item: a sharper perceived Combat heading (P3 quality lever).
- **FA.3** Pac-Man rejoins — ✅ PASS (2026-07-03). Unified world model on Pac-Man: continuant R²≈0 (forked) → **0.99**
  (unified), beats CV @junction; the dense occupancy field + M1 colour + round distinct sprite fixed the collapse
  WITHOUT needing the predictive-ε loop. Remaining: a Pac-Man proposer for the perceived-seed (FA.2.5-style) test;
  move the pacman data-gen selector into config.
