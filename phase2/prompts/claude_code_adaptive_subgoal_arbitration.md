# Claude Code — Adaptive sub-goal decomposition + goal-arbitration planner (Combat/existing games first, Pac-Man last)

**Role split:** this is the spec; you implement. This consolidates the sub-goal work after Phase A. It folds in four
changes and tests them **cheapest-first, protecting the existing games at every step, and only reaching Pac-Man last**:
(1) an invariance fix, (2) **adaptive (necessity-gated) decomposition**, (3) a **runtime goal-arbitration planner**,
(4) a fixed E2. Phase-A findings that drive this: potential shaping robustly un-collapses the value (keep), but the
WTA-as-policy-input HURTS (Pong regressed, Combat 43%<49%), and Combat's pre-reward states are a CONTINUUM
(silhouette 0.28) so the discrete-selector core is untestable there — Pac-Man is its venue.

## The full mechanism (all discovered/general — no game name, no hand-coded goal, on the model path)
- **Outer — multi-channel value (KEEP):** reward-magnitude channels (threat/progress/…). Needed for complex reward pools.
- **Inner — sub-goals, DISCOVERED:** cluster the state vectors in the H frames before each ±reward, per channel →
  prototypes `c`; `Φ(s)=exp(−‖s−c‖²/σ²)`, σ measured.
- **Invariance fix:** sub-goals enter ONLY as pure potential-based shaping reward `r=γΦ(s')−Φ(s)` (+ value heads).
  **Do NOT feed the selector/WTA as a policy input** — pure potential shaping is provably policy-invariant (cannot
  hurt an optimal policy); the Phase-A harm came from the non-invariant WTA-conditioning. This alone should un-regress
  Pong and stop WTA hurting Combat.
- **Adaptive (necessity-gated) recruitment — the key idea:** default = flat value, ZERO sub-goals. Recruit a sub-goal
  ONLY in states where the flat value cannot make direct progress toward reward — a value-gradient plateau on a path
  to reward. Operationalize: recruit from pre-reward clusters that sit in LOW-gradient regions (no action raises the
  flat V) and where reward is not imminent; equivalently, post-training TD-error hotspots of the flat value. Report
  how many sub-goals get recruited per game — the prediction is **Pong→0 (always progress), Combat→few/soft
  (continuum), Pac-Man→several discrete**. Decomposition DEPTH becomes data-driven.
- **Model-based predictive credit:** roll the forward model K steps and credit the sub-goal the rollout heads toward
  (enables the non-monotonic break-off). Keep it potential-form so invariance holds.
- **Runtime goal-arbitration planner (the dual of recruitment):** order goals by distance-to-final-reward (final on
  top; recruited sub-goals below). Each frame, from the top, pick the HIGHEST goal for which some action gives
  immediate progress (1-step lookahead: does any action raise `Φ_goal`, via the world model / Φ gradient); act toward
  it; descend only if none; re-ascend as higher goals open. `break-off→close→aim→fire` should EMERGE from greedy
  descent+re-ascent, no search. Test it as a control RUNG against the AWR value-policy.

Biology (motivation only, keep out of code): parallel appetitive/aversive channels + disinhibitory selection of the
highest-priority ACTIONABLE option + means-ends descent = a small artificial basal ganglia; recruit hierarchical
control only when the automatic path fails (dACC expected-value-of-control; model-free↔model-based arbitration).

## GOVERNING RULES
- **Discovered, not hand-coded** (no game name / no literal "approach/aim" on the model path; post-hoc labels for
  visualization only). **No hand constants** (cluster count, σ, horizons, recruitment threshold, K — measured/swept).
- **Potential-shaping stays invariant** (assert it). **One code path**, additive, flag-off ≡ today's model bit-identical.
- Mechanism tests run on the clean/ORACLE state (isolates the value); the deployed-perceived track is E2 + later.
- Code in `subgoal_value/`; **no shared-code change ships until it passes the non-reg gate below.**

## STEP 0 — BASELINE NON-REG ON ALL EXISTING GAMES (do this FIRST, before anything else).
Run `full_architecture/nonreg.py` (oracle controller + BFO) AND the perceived controller across the four existing
games — **pong, breakout, combat, space_invaders** — and record the table. This is the contract every later step must
match-or-beat (Combat is the one we may raise). Do NOT touch Pac-Man yet. Nothing proceeds until this baseline is
recorded.

## STEP 1 — Invariance fix. 
Sub-goals as pure potential shaping + value heads; remove WTA-as-policy-input. **Re-run the 4-game non-reg.**
*PASS iff* Pong is un-regressed vs STEP 0 and Combat's WTA-era harm is gone (≥ flat). If Pong still regresses, the
shaping isn't purely potential-based — fix that before proceeding.

## STEP 2 — Adaptive recruitment. 
Add the necessity gate (recruit only in barren-progress regions). **Re-run the 4-game non-reg.**
*PASS iff* the dense-reward games (pong/breakout/SI) are **INERT** (≈0 sub-goals recruited, win% = STEP 0) AND Combat
keeps the un-collapse + its modest lift. Report sub-goals recruited per game. This is the decisive test of the
adaptive idea — dense games must go inert by themselves.

## STEP 3 — Goal-arbitration planner. 
Add the runtime controller (highest actionable goal + descent/re-ascent). Ablate on the 4 games vs the AWR
value-policy; report win% + whether the plan is legible/sequential. **Re-run the 4-game non-reg.**
*Predictions:* Pong inert (never descends), Combat/SI get a legible multi-stage plan, and — the key one — the
arbitration controller stays functional where the AWR value collapsed (it arbitrates by progress, not by a scalar
value). If arbitration beats the value-policy on the sparse games with no regression, that is the headline.

## STEP 4 — Fixed E2 precision control. 
Re-run E2 (flat value on the PERCEIVED state + true heading, eval-only) with **3 seeds**, and DEBUG the Phase-A
below-random result (18% < random 25% ⇒ the run broke — eval mismatch / divergence / pipeline). Only then compare the
precision gap to the capacity gap. Do not draw a capacity-vs-precision conclusion from a broken control.

## STEP 5 — Pac-Man (LAST, the decisive discrete-chunk test). Only after STEPS 1–3 pass on the existing games.
Integrate Pac-Man into the controller harness (its controller is in `phase5`, not `nonreg_allgames.ADAPT` — that
gap errored Phase B). Run the full stack (adaptive recruitment + arbitration planner) on Pac-Man.
*This is where the discrete-chunk hypothesis lives:* Pac-Man has genuinely distinct modes (approach-pellet /
flee-ghost / hunt-after-power-pellet), so recruitment should yield **discrete** sub-goals (silhouette ≫ Combat's 0.28)
and the arbitration planner should switch among them crisply. Then run the **all-5 non-reg** (the 4 + Pac-Man).

## VISUALIZE THE PLAN (required; the payoff of the arbitration controller).
For Combat and especially Pac-Man: an overlay GIF annotating each frame with the ACTIVE goal (arbitration read-out),
the sub-goal potentials, and the action — so one WATCHES the plan (descend/re-ascend, approach↔flee↔hunt). Plus a
timeline plot of the potentials. A legible, sequential plan = the mechanism works; thrashing = it doesn't (report which).

## Persist
`subgoal_value/REPORT.md`: the STEP-0 baseline, the per-step 4-game non-reg tables (before/after), sub-goals recruited
per game, the STEP-3 arbitration-vs-AWR comparison, the fixed E2 (3 seeds), the Pac-Man discrete-chunk result, and the
plan visualizations. Sync `paper/full_architecture_reference.tex` (Planner: adaptive decomposition + goal-arbitration,
the ablation, the plan viz) + memory ([[artificial-basal-ganglia-value]]). **Honest outcomes are results:** "dense
games go inert, Combat/Pac-Man get a legible plan, arbitration beats the collapsed value" is the headline; a clean
negative (adaptivity doesn't make the dense games inert, or arbitration doesn't beat AWR) is equally reportable. No
forced passes; every shared change carries its all-games non-reg table.
