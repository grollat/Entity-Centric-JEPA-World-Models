# Research summary — Entity-Centric JEPA world model (as of 2026-06-13)

## The project in one line
A self-supervised world model whose latent is a set of **entity slots** with attention-based
relational dynamics, learned from pixels only. Breakout is the minimal testbed; the real goal is
**cross-game transfer** — apply the same architecture + recipe to a different game. Portability is the
success criterion, so the work is structured as a **scaffold-removal ladder**: strip every Breakout-
specific crutch one rung at a time, reading each negative result as a localization, not a failure.

## Where we are on the ladder
- **Rung 0 — working agent: closed (honest negative).** All components built, validated, and composed
  (binding, bounce dynamics, brick collision, paddle english, planning machinery). The aiming
  *necessity* test failed honestly: the WM planner (0.05) is indistinguishable from random (0.02)
  while the oracle-model planner solves it (1.00). The entire gap is **long-horizon precision**
  (~12px/5-step drift compounds over a 22-step shot), reframed as task-structure-dependent and
  **deferred to the cross-game phase** (a feedback-affording game turns open-loop precision into
  closed-loop correction).
- **Rung 1 — unsupervised binding: DONE (2026-06-12).** The keystone removal. The deployed agent now
  consumes **no sim seed or position** — it seeds the binder from pixels-only keypoints
  (Transporter + motion), assigns entity identity **appearance-free** (paddle = the keypoint whose
  motion correlates with the agent's own actions; ball = dominant 2D-mover), 100% stable, calibrated
  against the motion-blob track. Every pre-registered gate passed: specialization 1.00/1.00, real-seed
  rollout 9.0px (bar 16.5, beats constant-velocity 8/8), readout de-privileged at parity
  (0.998 = 0.998), english offset removable for free (corr 1.000), closed loop ~12.5 bricks/1k ticks.
  Audit-after confirms the deployed path is clean of seed/position reads; the pixel-seed BFO scorecard
  holds ball/paddle continuants + positions at ENCODED+USED.
- **Rung 2 — field as residual: IN PROGRESS, substrate proven, coupling stuck.** (Reframed away from
  "discover a grid," which would have re-encoded the Breakout lattice.) The "field" = the **mutable
  environment state the entity slots don't capture**, defined as the **dense conv1 residual after the
  entity keypoints are masked out** — no grid, no region, no appearance constants, self-supervised by
  construction. This is the part of the thesis meant to generalize.
  - **Stage-0 gate PASSED:** the residual carries brick occupancy at **0.998** (vs the 0.56 base-slot
    floor) while the paddle is removed (0.87 → 0.05); the energy map is bright on the brick band and
    dark on entities + empty play-area. A non-grid guard (bricks scattered off-lattice) still reads
    **0.90**, so the construction is position-general, not a re-fit lattice.
  - **Coupling is the open problem.** Training the entity↔field coupling on the raw 32-channel dense
    read stalls: present-bounce **0.59** (hand-grid reference ~0.79), routing **mis-emerges to the
    paddle slot**, and the mutable update is **~0**. The bounce is provably *in* the residual (0.998
    linear) but the coupling can't **enact and route** it — the project's recurring **decode-vs-use
    gap** ("readable, not simulated"), now at the coupling.

## The immediate decision (held for steer)
Rather than tune blind (two iterations spent), a **diagnostic pass** is specced
(`claude_code_GEN2_coupling_diagnostic.md`) to split the bundled symptom before choosing a fix:
- **Probe A — oracle routing:** hard-route the injection to the ball slot. If present-bounce recovers
  → **routing-bound** → fix = speed-σ anchored read (now genuinely motivated; see theory below). If it
  stays ~0.59 → **enactment-bound** → fix = a learned low-dim bottleneck, *not* the hand presence/
  absence scalar (which would re-introduce exactly the kind of scaffold the rung removes — last resort).
- **Probe B — read-dimensionality sweep:** is the dense read just too noisy/high-dim, or does the
  signal genuinely need a presence assumption?
- **Probe C — target density:** `mutable ~0` is a separate failure (entity→environment); likely the
  G2b sparse-target trap (supervise dense next-state, not the sparse change).
- **Probe B′ (proposed):** a **differential read** — surround-normalized occupancy (spatial contrast,
  for the bounce) + a temporal-difference channel (for the update) — motivated by the saliency insight
  below; predicted to fix enactment without conceding any scaffold.

## Two theories parked (decision-relevant, for later)
- **Focus is a signal-to-noise rung, not a Breakout gap.** Learned spatial focus (the speed-modulated-σ
  anchored read) cannot be validated on Breakout — a 6×8 sparse field has no SNR pressure, so averaging
  is the correct answer and focus has nothing to win (this reinterprets the focus-v1 negative: focus
  didn't fail to emerge, it wasn't needed). It earns its keep only at field complexity (dense/dynamic
  games) or under an imposed read-bandwidth cost. Placed at the first dense-field cross-game rung.
- **The field representation must be differential, not absolute.** The coupling stall looks like a
  saliency problem: an absolute-level dense read is dominated by the static bulk, so the one relevant
  cell is a tiny fraction (a blink on a static horizon). Biology's answer — spatial center-surround +
  temporal transients + divisive normalization — maps onto a **surround-normalized + temporal-diff**
  field read, and the north-star version is a **prediction-error field** (the coupling reads *surprise*
  = observed − predicted field; static → 0, unexpected → salient; self-supervised, JEPA-aligned).

## What Breakout does and does not prove (honest scope)
- **Proven:** the entity-centric architecture runs end-to-end **from pixels** (seed, readout, closed
  loop); binding specializes cleanly (one slot per object); the relational predictor learns bounce
  *interactions* (2.7–12× over constant-velocity), not linear motion; capabilities compose on a frozen
  core via masked injection modules; the non-entity static state surfaces as a grid-free residual.
- **Not proven (the open frontier):** the entity↔environment **coupling** on a generic substrate (the
  current rung-2 block); long-horizon **precision** sufficient for one-shot aiming (deferred); and —
  the actual claim — that the **same de-scaffolded method works on a different game** (cross-game).

## Forward order (unchanged)
Rung 2 (field-as-residual + coupling, which folds in rung 3's learned routing) → rung 4 (self-supervised
field dynamics: drop the true-grid `L_occ` target) → rung 5 (physics from data: make `L_gate`
sign-agnostic / drop it) → **cross-game** on a complexity gradient (custom Pong → Combat/tanks, where
both the precision-feedback reframe and the focus theory get their first real tests) → sample-efficiency
curve **last**, on the generalized architecture.

## Key artifacts
Living state: `STATUS.md`, `RESEARCH_LOG.md`, `GENERALIZATION_ROADMAP.md`, `architecture.html` (live
dashboard). Rung reports: `GEN1c_FOLDIN_REPORT.md` (rung 1), `GEN1_BINDING_REPORT.md`,
`FOCUS_ATTENTION_REPORT.md`, `BFO_PROBING_REPORT.md`. Active handoffs:
`claude_code_GEN2_residual_field.md`, `claude_code_GEN2_coupling_diagnostic.md`,
`claude_code_focus_v2_speed_sigma.md`. Results: `results/gen1c_*`, `results/gen2_stage0_*`,
`results/gen2_nongrid.npz`, `results/bfo_scorecard_breakout_*`.
