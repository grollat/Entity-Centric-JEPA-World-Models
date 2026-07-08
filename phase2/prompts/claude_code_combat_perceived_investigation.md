# Claude Code — Combat perception-only: DIAGNOSE-then-FIX (do not re-fork)

**Role split:** this is the spec; you implement. Combat perceived sits at chance while oracle-state = 62%.

**Round 1 (done, in `combat_investigation/`) refuted the perception-selection hypotheses:** the opponent IS in the
state (100% @ 3px), presence is NOT inverted (movers 0.89 > static 0.41), the teacher is fine (66%; approach makes
it WORSE). Measured root symptom = the multi-channel VALUE collapses on the perceived state (std ≈ 0.01 → near-uniform
policy → the tank spins/fires in place = inaction); more data doesn't help ⇒ an information/capacity problem, not
optimization.

**Round 2 (this prompt) — two LIVE hypotheses, separated by experiment before any fix is built:**
- **(A) perception-precision.** The aim feature is degraded: heading fires 92% but with **31° error**, because
  `perceived_state._heading` is the pre-build-5 coarse read, not the validated build-6/7 proto-object + barrel-vec
  read (2°) — a dropped capability.
- **(B) value-capacity / hierarchy.** The value decomposes only by reward *magnitude* (degenerate on Combat's single
  ±1) and truncates returns at ~19 frames, so it has **no sub-goal / temporal credit** — it cannot represent a
  multi-stage, non-monotonic plan ("break off → close → aim → fire," where step one looks worse before it pays).
  AWR may merely be imitating the heuristic teacher, not planning.

Run the two separating experiments (E1/E2) FIRST; they say which lever (A, B, or both) actually moves the needle.
Then fix only that, general + inert, behind the all-5 non-reg gate. No blind re-implementation, no re-fork.

## Hard constraints (the last attempt violated these)
- **Do NOT re-fork Phase 3.** `phase3/combat_value.py` is oracle-slot + Combat-specific; the cumulative-motion
  mover-ranking port already regressed Pong (21→0) and SI (62→37) because it was not inert. Any change to the
  shared path must be **general and inert on the other four games**, proven by re-running
  `full_architecture/nonreg.py` on all 5 with **zero regression** on pong/breakout/SI before the step counts as done.
- **Perception-only invariant.** The oracle state (`nonreg_allgames.gstate`, reads `g.info`) is a **diagnostic
  scaffold and data-gen teacher only**; the deployed target stays the perceived state. `g.info` never feeds a
  deployed action (only the eval-only `win()` scorer). No Combat name on the model path except `config.py`.
- **No hand constants.** Any threshold/horizon is measured and reported, not tuned to pass.
- **Everything scored against eval-only groundtruth** = `config.role_slots(g.info)` (Combat: effector=green tank,
  opponent=blue tank, shells). Used to SCORE the diagnostics, never to seed.

---

## NON-REGRESSION GATE — all games, every shared-code change (MANDATORY, this is the whole point)
The last attempt regressed Pong and SI. So **any** change that touches shared code (`perceived_state.py`,
`perception.py`, `world_model.py`, the planner in `nonreg_allgames.py`, `config.py`) must, before it counts as done,
re-run **both** non-regs across **all five games** and match-or-beat every number except Combat (which we are trying
to raise):

1. `full_architecture/nonreg.py` — the oracle-state controller + BFO, all 5.
2. `full_architecture/perceived_controller.py` — the perceived controller, all games it runs on.

**Recorded baseline (the contract — do not regress any non-Combat cell):**

| game | oracle WIN% | perceived WIN% | BFO |
|---|---|---|---|
| pong | 100 | 21 | PASS |
| breakout | 100 | 100 | PASS |
| **combat** | **58** | **~chance (7/24)** ← raise this | PASS |
| space_invaders | 75 | 62 | PASS |
| pacman | (oracle seed) | pending proposer | PASS (slot-std 0.11) |

Rule: a single regressed non-Combat cell ⇒ the change was **not inert** ⇒ revert it and find a general form. Put the
full before/after 5-game table in the report for **every** D4 iteration. Diagnostics D0–D3 must be **non-invasive**
(separate scripts / added logging only — no edit to the shared model path), so the gate binds specifically at D4 and
any shared change.

---

## ROUND 2 — the decisive split: perception-precision (A) vs value-capacity (B). Run BEFORE any fix.
Both experiments are on the ORACLE or oracle-augmented state, so they isolate the value from perception. Neither
edits the shared model path (non-invasive).

**E1 — value capacity (tests B).** On the ORACLE state, compare the current flat multi-channel value/AWR (baseline
62%) against a **sub-goal / hierarchical value** and report the win-rate delta. Concretely, the hierarchical value =
dense intermediate credit derived from the **world-model rollout**, not from reward magnitude: predicted-progress
(closing distance / relative bearing improving), predicted-threat (an opponent shell on a collision course),
predicted-aim (rolled own-shell intersects the opponent) — each a measured, observable sub-signal the value learns
alongside the terminal ±1. (This is the counterfactual short-horizon objective, `phase4/si_counterfactual.py`,
generalized into the value; keep it game-general — no Combat-named sub-goals, derive them from the rollout.)
- **Decision:** oracle hierarchical ≫ 62% ⇒ the flat value was the bottleneck (hypothesis B) → build it. Oracle
  hierarchical ≈ 62% ⇒ the ceiling is the game/teacher, not the value → B is not the lever.

**E2 — precision (tests A).** Run the current flat value/AWR on the PERCEIVED state, but swap in the TRUE effector
heading (eval-only, from `g.info`, used only to build the aim feature — not an action). Does the value un-collapse
(std off ≈0.01) and win-rate rise?
- **Decision:** yes ⇒ aim precision was the missing feature (hypothesis A) → port the barrel-vec read (D4-heading).
  Still collapsed ⇒ a good state is not enough → capacity (B).

**The 2×2 verdict** dictates D4: A-only → heading port; B-only → hierarchical value; both → both; neither → the
oracle ceiling (62%) is the honest wall and Combat perceived is a documented limit. Report E1/E2 numbers before
touching shared code.

---

*(D0–D3 below were Round 1 — DONE; their results are summarized in the intro. Kept for reference / re-run if a
Round-2 result contradicts them.)*

## D0 — The split + the oracle ceiling (confirm perception is the wall; set the target).
We already know oracle-state Combat = 58% vs perceived ≈ chance ⇒ the gap is mostly perception. Make it crisp and
size the planner/teacher headroom on clean state.
- Run the ORACLE-state controller (`nonreg_allgames` value+AWR on `gstate`) on Combat with (i) the current
  `combat_heur` teacher and (ii) an **approach-augmented** teacher (add UP when the opponent is far AND roughly
  aimed — the sim: UP = drive along heading; shells are ranged but a moving target is easier to hit up close).
  Report win% for each and the teacher's own win% for each.
- **Decision:** if oracle-state ≫ perceived (expected), the wall is perception → D1/D2 are the priority, and the
  approach-augmented teacher's oracle-ceiling is the target the perceived controller should approach. If oracle-state
  is ALSO poor, the reward/credit is (also) broken → add a reward/horizon sub-investigation before D4.

## D1 — Instrument the perceived state (is the right thing even in it?).
On ~5 Combat episodes, log per frame, scored against eval-only groundtruth:
- **effector correctness:** is the channel chosen by `_effector_channel` within ~6px of the true green tank? (fraction of frames)
- **opponent presence:** does the true blue opponent fall in ANY of the KG selected mover slots in `_build_one`? (fraction)
- **what got selected instead:** for frames where the opponent is missing, where are the selected "movers" (static field / walls)?
- **Reconcile** the seed-probe's Combat recall 0.88 with the inverted-presence note: split recall by role (effector
  vs opponent vs shells) — the hypothesis is the large green effector inflates aggregate recall while the
  opponent/shells are dropped.
- **Decision:** low effector-correctness ⇒ D2(b); low opponent-in-state ⇒ D2(a). This is the crux measurement.

## D2 — Localize the three candidate perception faults.
- **(a) Mover selection / presence inversion.** Histogram the proposer presence of TRUE movers (opponent + shells,
  matched to groundtruth) vs static field/wall keypoints. Confirm/quantify the inversion (note claims movers
  0.09–0.33, corners ~1.0). Does motion (the magno channel) or chroma (green/blue vs grey walls) separate movers
  from field where presence does not?
- **(b) Effector agency.** For the true effector channel, compare R²(action → Δposition) vs R²(action → Δheading).
  Combat's BFO agency was 0.17 on Δposition; if Δheading R² ≫, the agency rule is blind to a rotation-effector.
- **(c) Heading reliability — and the DROPPED estimator.** Fraction of frames `_heading` returns non-zero for the
  true effector, and its angular error vs the true heading (measured: fires 92% but **31° error**). Note WHY:
  `perceived_state._heading` is the *pre-build-5* coarse read (fixed R=6 window + 2nd-moment) — the exact estimator
  the Combat orientation saga proved COLLAPSES during translation (motion-defined window drops the barrel). The
  unified perceived path never inherited the validated build-6/7 read (proto-object window + **barrel-vec, 2°**) in
  `phase2/portability/combat_rotation_observability.py` / `combat_pose_improved.py`. So measure the CURRENT `_heading`
  error AND the validated barrel-vec read's error on the same frames — the gap is the dropped capability.

## D3 — Teacher / data competence.
- Measure the current `combat_heur` win% over ~50 episodes (not the GIF sample). Confirm it never uses UP (approach).
- Add the approach term (from D0-ii); re-measure win%. Report whether a competent, approaching teacher exists —
  AWR cannot imitate behavior the teacher never produces.

---

## D4 — Fix ONLY the confirmed faults (general + inert; non-reg gated). Branch on E1/E2 (then D1–D3).
Apply only the mechanisms the experiments confirmed; each must be game-general and pass the all-5 non-reg with no
regression. Candidate fixes (choose per the evidence, do not add all blindly):
- **Value capacity / hierarchy (if E1):** add **model-based sub-goal credit** to the value — dense intermediate
  signals from the world-model rollout (predicted progress / threat / aim), learned alongside the terminal ±1, so a
  multi-stage non-monotonic maneuver gets credit its horizon-truncated flat return never sees. Derive the sub-goals
  from the rollout (the counterfactual objective generalized), **not** as Combat-named rules — it must help every
  sparse-reward game and stay inert where the flat dense-reward value already works (Pong/SI: verify via the gate).
  This is the more general, more valuable fix if E1 confirms it.
- **Mover selection (if D2a):** rank/keep movers by a **motion-and-presence** criterion (a keypoint is a mover if it
  is co-located with magno motion energy OR has high presence), and/or use the **chroma/appearance** embedding to
  reject the grey field — NOT a bare motion ranking (that dropped presence and regressed Pong/SI). The rule must be
  inert where presence already works (movers move, and are coloured, in every game).
- **Effector agency (if D2b):** the effector channel = argmax over R²(action → Δposition) **and** R²(action →
  Δheading) — take the stronger response, so a rotation-effector is found by its heading. Inert where the effector
  translates (Δposition R² already dominates).
- **Heading (if D2c) — PORT, do not reinvent.** The likely primary lever. Replace `_heading` with the ALREADY-VALIDATED
  build-6/7 read: proto-object window (locate-by-motion, delimit-by-appearance-contour) + **barrel-vector** absolute
  heading (2° at native 84px), from `phase2/portability/combat_rotation_observability.py` / `combat_pose_improved.py`.
  This is a dropped capability, not new research. Keep it general/inert (round effectors → isotropic → still 0, so
  Pong/Breakout/SI unaffected — verify via the non-reg gate). Complementary: **shell-direction efference** — a fired
  shell's velocity equals the heading (`combat.py`: shell v = (cosθ,sinθ)·speed), a bright magno-visible 2–3-frame
  finite-diff that calibrates absolute heading right when aiming matters. Re-measure the aim error (target ~single
  digits) AND whether the multi-channel value un-collapses (std off ≈0.01) once the aim feature is sharp.
- **Teacher/reward (if D0 or D3 flagged it):** ship the approach-augmented teacher for data-gen; if D0 showed the
  oracle ceiling is reward-limited, shape or re-horizon the credit for the delayed hit (measured, not hand-set).

After **each** fix iteration: run the full **NON-REGRESSION GATE** above — both non-regs, all five games — and put
the before/after 5-game table in the report. Combat perceived WIN% must rise above its ~chance floor **and** every
non-Combat cell (Pong / Breakout / SI oracle+perceived, Pac-Man BFO) must match-or-beat the recorded baseline. Any
regression ⇒ the fix is not inert ⇒ revert and generalize. A Combat gain bought with a Pong/SI loss does not count.

---

## Persist
`phase4/` (or a `combat_investigation/` note) + a short `COMBAT_PERCEIVED_INVESTIGATION.md`: the D0–D3 measurements
(the numbers, not adjectives), which faults were confirmed, the D4 fix(es) applied, and the before/after 5-game
NON-REGRESSION GATE (both the oracle `nonreg.py` and the perceived controller, every game). If a fix lands, sync
`paper/full_architecture_reference.tex` (the perceived-controller row + a note on the
Combat perception fix), memory ([[full-architecture-unification]], [[oracle-is-datagen-only]]), and snapshot.
**Honest outcomes are results:** "Combat perceived is a perception wall, here is exactly which slot is wrong" is a
publishable finding; a forced pass that regresses the others is not. Stop and report if a diagnostic contradicts the
hypothesis (e.g. the opponent IS reliably in the state) — then the wall is the planner and D4 changes accordingly.
