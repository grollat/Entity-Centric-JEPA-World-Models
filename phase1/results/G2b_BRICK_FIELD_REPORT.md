# G2b — mutable brick occupancy field: a measured NEGATIVE result

## Verdict: FAIL on the decisive gate (4). The frozen-core + residual approach does not learn
## brick-dependent collision. This localizes what the next architecture phase must solve.

## Gates (two training runs; fixes between them shifted symptoms, not outcome)
| gate | result | status |
|---|---|---|
| 1 target-density precheck | dense next-occupancy empty-frac 0.45 (vs 0.06% change) → supervise dense state | ✅ |
| 2 no-regression | masked correction: 0% out-of-region (core preserved) | ✅ (by construction) |
| 3 brick_hit one-step F1 | **0.38** (run1 prec/rec 0.64/0.28; run2 0.27/0.63 — F1 capped) | ❌ (target 0.6; = B-light flat-grid ceiling) |
| 4 counterfactual collision (decisive) | present Δy +3.3 vs gap +1.5 — field does NOT drive bounce, 36% (backwards, both runs) | ❌ |

## TWO SEPARATE findings, two different causes (do not merge them)

### Finding 1 (HEADLINE, architectural) — gate 4: collision is not a frozen-core residual
**Brick-dependent bounce does NOT learn as an additive correction on the frozen core** (gate 4 fails,
consistently *backwards* across two runs: a present brick makes the predicted ball descend *more*, not
bounce up). The frozen ball predictor already bakes in an occupancy-*averaged* brick-region bounce; a
rare-event additive correction (masked, 15× hit-weighted) cannot re-shape it and even learned the wrong
sign. **Fix: condition the ball predictor on the local field and train JOINTLY (end-to-end ball+field),
so the bounce is occupancy-dependent by construction — not corrected after a frozen average.** This is
the genuine "learned unseeded entity" step; the residual shortcut is measured as insufficient. Clean,
generalizable: *occupancy-dependent collision must be built into the dynamics core, not added to it.*

### Finding 2 (DEMOTED proxy, NOT architectural) — gate 3: one-step brick_hit is discontinuity-capped
One-step brick_hit caps at F1 ~0.38, but a no-model diagnostic (probe on TRUE state → brick_hit) shows
this is **neither a representation gap nor a stride artifact**:
| probe (true state) | best-F1 |
|---|---|
| stride-3, position-only (mimics G2b head) | 0.27 |
| stride-3, position + velocity | 0.35 |
| stride-1, position + velocity (finer resolution) | **0.15 (WORSE)** |
Even with *perfect* position+velocity+grid, one-step brick_hit caps at 0.35, and **finer stride makes
it worse** (rarer per-window; hit often lands 2–3 ticks ahead). The cause is that one-step brick_hit is
a **discontinuous geometric collision event** (≈3px flips clip-vs-miss via swept collision) that a
generic head can't learn from continuous features — independent of architecture or stride. (The stride
hypothesis was explicitly tested and REFUTED — unlike a post-hoc story.) **So gate 3 is DEMOTED:** it is
a capped proxy, not a requirement. Joint training won't raise it and doesn't need to — the capability
aiming needs is **rollout-level collision correctness (gate 4)**, where the brick consequence falls out
of the predicted collision, not a separate one-step rare-event classifier.

## Structural result (recorded as what it is)
This is the project's first **many-and-spatial** entity class (~48 bricks), correctly represented as a
queried field (not 48 slots) — that part is right and reusable. What does NOT work is grafting its
dynamics onto a frozen seeded-entity core. The scaffolded model represents seeded entities (ball,
paddle) and can be *probed* for grid state, but cannot acquire a new entity class's *dynamics*
without joint training. That defines the next architecture phase.

## Artifacts
`jepa/g2b_brickfield.py` (field + local read + occupancy head + residual bounce, 4-gate suite);
`jepa/g2b_brickfield.pt`; `results/g2b_train.txt`, `results/g2b_eval.txt`. Frozen world model preserved.

## v2 PRECONDITION CHECK (teacher-forced, true grid, collision-enriched coupling) — RESULT
Trained ONLY the coupling (true local occupancy → Δball-slot), 50/50 collision-enriched, lr 1e-3:
- **The bounce FLIPPED from backwards to correctly-signed:** G2b residual sep **−1.80** (present descends
  more) → enriched coupling sep **+3.90** (present Δy −4.18 = bounces UP, gap −0.27 = continues).
- **Verdict: BOTH possibilities, and that's the recipe.** (1) The coupling IS learnable from the local
  field — the joint-conditioning architecture is the right direction. (2) But it required **collision
  rebalancing** (50/50) to flip; the natural 2.8% rarity is exactly why the frozen residual learned
  backwards. Not yet robust (frac(present<gap) 60% — strong mean, noisy per-case), so enrichment is
  necessary but not sufficient.
- **This de-risks the "lightly fine-tune" spec — and corrects it:** a light fine-tune on natural data
  would have failed and falsely refuted the correct architecture. v2's measured recipe is joint
  field-conditioning **+ collision-event rebalancing**, trained hard, gated on per-case robustness.

## Next (decision for review — do NOT proceed unprompted)
B-heavy v2 targets **gate 4 only** (the real fix): lightly fine-tune the ball predictor conditioned on
the local field, end-to-end, so collision is occupancy-dependent by construction. Gates: (2) real
no-large-regression budget on the protected core's ball/paddle/wall metrics; (4 DECISIVE) rollout
collision-correctness — bounce off present bricks, pass through broken ones, with a mid-rollout break.
**Do NOT chase gate 3** (one-step F1) — it is discontinuity-capped (~0.35 even with perfect state) and
joint training won't move it; demote it to a non-gate diagnostic. Before reading gate 4 as a blocker,
also check whether rollout collision-correctness can be high while one-step F1 stays ~0.35 (it should —
they measure different things). Only after gate 4 passes does G3b aiming become an honest necessity test;
the sample-efficiency curve comes after that.
