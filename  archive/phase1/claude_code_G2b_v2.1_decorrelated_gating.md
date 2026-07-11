# Claude Code — G2b v2.1: make occupancy NECESSARY via collision-rich NATURAL data + gating loss

## Why v2 failed (read first — it reframes the fix)
v2 (`jepa/g2b_v2.py`) injected a local-occupancy read into the predictor input and lightly
fine-tuned. Eval: counterfactual present-cell bounce **0.39**, empty-cell ghost **0.48**,
true-collision per-case **0.66**. The injection was ~inert.

The cause is NOT "input-injection < additive residual." It is that **nothing in v2's training made
occupancy necessary.** `L_ball` only asks the prediction to match the true next ball slot, and on
the 50/50-enriched set the bounce is predictable from **approach geometry alone** (the ball sits at
the brick boundary on collisions) because geometry and occupancy are **confounded**. So the
predictor solved the loss through the frozen core's geometry-bounce and left `occ_proj` dead.
Fingerprints: ghost 0.48 ≈ the frozen core's occupancy-AVERAGED region-bounce showing through
unmodified; true-collision 0.66 = geometry carrying real collisions; counterfactual 0.39 = toggling
occupancy in isolation moves almost nothing. This is the **paddle-tracks-ball confound again**
(RESEARCH_LOG lessons #1, #9): solved via the confound, target variable left uninformative.

**Lever = decorrelation (make occupancy necessary) + an explicit gating loss. Coupling form is
secondary** (settled by precheck 0, not by reverting a locked decision).

## Why the v2.1-precheck blocked, and the data decision (this is the scope step)
The decorrelated-matched-pair precheck confirmed the recipe is sound (geometry AUC **0.492** — when
present/empty are decorrelated, occupancy is the only cue) BUT found the natural data can't supply
the signal: descending-into-cell cases 23,359, present only **1%**, present-bounce events only
**142 — all in row 0**. Two structural reasons: the dense `np.ones` brick grid **shields lower
rows** (the ball meets row 0 first), and the keep-alive/random collection policies **never aim**, so
the ball never drives deep into a surviving low brick.

**Key reframe (decides the path): the gap is a missing BEHAVIOR, not a missing observation.** A
present brick in row 3 with the ball descending into it is a perfectly real, physical, in-deployment
state — an *aiming* agent observes it constantly. It's absent from the data only because
`TrackingPolicy`/`RandomPolicy` don't aim. So the fix is to **collect the observations from play
that actually exercises the bricks** — NOT to manufacture counterfactual states.

**Locked data decision:**
- **Train on collision-rich NATURAL full-game rollouts.** Do not fork/snapshot mid-trajectory
  counterfactual states for training, and do not analytically synthesize collision targets — both
  feed the model experience an agent wouldn't observe (the latter also re-injects the physics we're
  trying to show the model *acquires* — the rejected G2 fork A). Keep training observations on the
  natural manifold.
- **Source A (primary, practical): legal partially-cleared starting boards.** Generate many episodes
  each seeded with a fresh sparse-but-legal brick board (each cell present iid p≈0.3, guaranteeing
  isolated present bricks in *every* row), then let the EXISTING tracking/random policies play
  normally. Every collision transition after launch is byte-identical to what the ball experiences
  mid-game — the ball has no memory of how the board got sparse. The only idealization is the
  initial board's *provenance*; state it honestly in the report.
- **Source B (faithful follow-up): a directed/aiming play policy** that opens channels and drives
  the ball deep — zero idealization, genuinely observed aiming rollouts (the deployment behavior).
  More work; run it as the confirmation pass after Source A.
- **No matched pairs required.** Matching was only a way to *guarantee* decorrelation; the confound
  check measures it directly. **Certify decorrelation on the new data by geometry-AUC ≈ 0.5**
  (geometry-only predictor of bounce-vs-passthrough), the same gate the precheck already used. If it
  passes, occupancy is necessary and the gating loss has real signal — statistical decorrelation
  from natural rollouts is the project's standard (binding was decorrelated via random-policy play,
  not forced states).

**The clean methodological line (write it into the report): forking is for EVALUATION, not training.**
The gate-2 counterfactual toggles the occupancy input to *measure* the trained model's present-vs-gap
response — probing a model, not feeding it fake experience. Training data stays on the natural
observation manifold; the counterfactual lives only in the eval.

## Data engine to build (`breakout_sim` + a new records dir)
- Add a legal sparse-board init: after `core.reset(seed)`, set `core.bricks = mask` where `mask` is
  an iid-p≈0.3 `uint8` grid with ≥1 present cell per row (resample if a row is empty). `core.bricks`
  is already a settable array — start-of-episode only, then pure natural rollout. (Optionally expose
  `reset(brick_mask=...)`.) Use endless/keep-alive if needed so episodes stay long enough to be
  collision-rich; refresh the sparse board on a new episode rather than mid-episode.
- Generate to `data/records_sparse/` (e.g. ~40–60 episodes, tracking+random mix). Keep the natural
  dense `data/records*,` for the DENSE gate-4 transfer test below.
- Reuse `BrickDataset`/`_replay_with_bricks` to materialize transitions + true grids.
- NOTE platform divergence: replay length differs Mac-vs-Linux (chaotic life-loss timing); generate
  AND consume the records on the same machine, and persist arrays (below) — don't rely on
  re-deriving from records elsewhere.

## PRECHECK 0 — settle the coupling form on the NEW data (cheap, ~30–60 min)
Frozen everything except the coupling; train ONLY the coupling on the collision-rich natural data
with `L_gate`; evaluate on held-out natural collisions. Compare forms by a **pre-committed rule**:
- **A — additive signed residual:** `pred = frozen + corr(z_ball, O_local)` (v1 form).
- **B — joint light-finetune + injection:** v2's form but on decorrelated data + `L_gate` (isolates
  whether the fix was the data/loss, not the form).
- **C — signed occupancy gate:** `pred = frozen + (2*g(O_local) − 1) · bounce(z_ball)`, `g∈[0,1]`
  (can ADD bounce on present and SUBTRACT/cancel it on empty — the ghost lives in the frozen core's
  averaged region-bounce, so the form MUST be able to suppress, not only add).

Metrics on held-out natural collisions (BOTH required): per-case present-vs-gap separation
`frac(present_Δy<gap_Δy)` and `frac(present bounces)`; ghost `frac(empty-cell predicted bounce)`.
**Decision rule (pre-committed):** highest present-bounce rate SUBJECT TO ghost < 0.10; if A and C
tie within noise prefer C. Record all three — this adjudicates "form vs necessity," the transferable
result.

## Cheap prechecks to PRE-REGISTER before the long run (in the report)
- **Confound AUC on the new data:** geometry-only bounce predictor AUC ≈ 0.5 (must pass, else the
  sparse-board data is still confounded — fix before training).
- **Coverage:** count present-bounce and empty-passthrough events PER ROW; confirm both classes are
  populated in every row (the whole point of the sparse boards). Report the per-row counts.
- **Gate-2 bar:** per-case **≥ 0.89** (2-decision shot, 0.894²≈0.80). State WHICH metric it applies
  to (see Gates).

## Gates (honest definitions — last run headlined the harshest probe against the wrong bar)
| gate | definition | target |
|---|---|---|
| 1 no-regression | v2.1 vs frozen ball-pred ‖Δ‖ OUTSIDE brick region; 80-window wall/paddle battery | ≤10% of slot increment |
| 2 per-case (PRIMARY) | **true-collision** per-case correct (ball bounces up on REAL collisions) — the metric the 0.89 bar was derived for | ≥ 0.89 |
| 2 mechanism (diagnostic) | counterfactual present-vs-gap per-case `frac(present_Δy<gap_Δy)`, occupancy toggled in isolation (eval-only fork) | report DISTRIBUTION |
| 3 ghost | empty-cell wrongly predicted bounce | < 0.05 |
| 4 DECISIVE | **rollout collision-correctness with a mid-rollout break**, run on the DENSE/natural layout: bounce off present bricks, pass through broken ones, mutable field flips the broken cell | bounce-then-passthrough correct through the break |

Notes:
- **Report gate 2 as a per-case DISTRIBUTION, never a mean.** The coupling check's "60%" was a
  bimodal aggregate (~38% strong-correct, ~42% **backwards**, mean carried by the positive tail). The
  mean passed while ~40% of cases were sign-flipped. Pass = collapse of the **backwards mass**
  (delta < −0.5 small) AND ghost-mass < 5%, not a mean crossing zero.
- **Gate 4 has never been run and is decisive.** Run it on the DENSE natural layout (not the sparse
  training boards): because the gating reads only the *local* 3×3 occupancy, it should transfer from
  sparse-board training to the dense deployment field — demonstrating that transfer IS the
  aiming-relevant claim, not just a risk. If it fails to transfer, that localizes a sparse→dense gap
  before G3b. Resolve predicted-vs-true trajectory through the break from the ARRAYS, not the GIF.

## CRITICAL — persist per-case arrays (platform divergence; the reviewer can't regenerate them)
The sim is deterministic within a platform but NOT bitwise-reproducible across platforms (records
replay to ~135k transitions on Mac/mps, ~73k in a Linux sandbox — chaotic life-loss timing). Data-
derived scalars cannot be re-derived off-Mac. So **`np.save` the raw per-case arrays** for every
gate to `results/g2b_v2.1_*.npz`: `vp` (present Δy), `vg` (gap Δy), `delta`, `true_coll_correct`,
ghost flags, per-row coverage counts, and the gate-4 rollout trajectories (`pred_xy`, `true_xy`,
`break_step`, per-cell occupancy). Means in the txt are not enough for per-case review. Also save the
sparse-board masks / seeds used so the data is reproducible on the same machine.

## Build notes
- Reuse `jepa/g2b_brickfield.py` (`BrickField`, `_load_frozen`, `BrickDataset`, `in_brick_region`,
  geom consts) and `jepa/g2b_v2.py` (`V2`, eval gates) — extend, don't rewrite. Add `L_gate`, the
  sparse-board data path, and form C as a small variant.
- Frozen base stays `jepa/entity_jepa_phaseB1_motion.pt` (protected); gate 1 must hold on the new
  data (ball/paddle bind the same regardless of brick layout; the local read is unaffected by distant
  bricks).
- Save the winning model `jepa/g2b_v2.1.pt`; write `results/G2b_v2.1_REPORT.md` with the precheck-0
  table (A/B/C), the pre-registered prechecks (confound AUC, per-row coverage), and all four gates
  as per-case distributions.

## Do NOT
- Do NOT train on forked/snapshot counterfactual states or analytically-synthesized collision
  targets — training observations stay on the natural manifold (forking is eval-only).
- Do NOT proceed to G3b until **gate 4** passes.
- Do NOT chase one-step brick_hit F1 (old gate 3) — demoted, discontinuity-capped (~0.35 even with
  perfect state); the capability lives at the rollout level.
- Do NOT report any gate as a mean. Per-case distribution or it didn't happen.
- Do NOT reframe this as "the joint-conditioning bet was wrong." The precheck decides the form; v2's
  established cause is that occupancy was never made necessary.

## Transferable result this run banks (state it explicitly)
Learning a rare causal interaction against an occupancy-averaged prior is governed by **whether the
training makes the cause necessary** — decorrelate the confounded geometry by collecting the
observations a task-doing agent would actually see (here: collision-rich natural play), then
supervise the gate — **not** by the coupling form, and **not** by manufacturing counterfactual
experience. Under-weight → wrong sign (v1); over-weight collisions → ghosts (v2); confounded geometry
→ inert channel (v2). Recipe: collision-rich natural data (decorrelation certified by geometry-AUC ≈
0.5) + explicit gating loss, coupling form chosen empirically (precheck 0) under a ghost-suppression
constraint, gate-4 rollout transfer-tested on the dense layout.
