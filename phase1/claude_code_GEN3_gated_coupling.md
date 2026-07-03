# Claude Code — Rung 3 fix: field-gated coupling (make routing emerge)

> Plugs into `claude_code_GEN3_routing.md` — same field, same gates, same close-out. This changes ONLY
> the coupling so routing emerges instead of mis-routing to the paddle (Stage-0 baseline 2.21 vs 1.07).

## Why this is the fix (and why it's not a scaffold)
Naive shared per-slot coupling `f(z_k, read_k)` mis-routes because nothing forces "empty read → no
interaction": the paddle slot, reading empty space, can still emit a correction driven by its own
content `z_paddle`. The fix is to make the coupling **identically zero when the field read is empty**, so
a slot over empty space contributes nothing by construction and cannot mis-route — only a slot reading
real brick structure (the ball entering the field) corrects. Routing then *emerges* from where the field
structure is, instead of being learned against the averaging/mis-route attractor.

`gate(0)=0` is a **game-agnostic inductive bias** — "no field present → no field interaction." It names
no slot, masks no region, encodes no Breakout constant. It is the differential principle made
architectural, and it ports.

## Two formulations (try the first; it's cleaner)
1. **Subtractive empty-baseline (preferred):**
   `corr_k = f(z_k, read_k) − f(z_k, ∅)`  where `∅` is the zero/empty field read.
   - Zero by construction on empty read (parameter-free gating).
   - It is exactly the present-vs-empty counterfactual the ghost-gate already measures → ties routing to
     the bounce's own causal structure.
   - Shared `f` across all slots; `corr_k` added to slot k; predictor rolls as usual.
2. **Multiplicative gate (alternative):**
   `corr_k = g(read_k) · f(z_k, read_k)` with `g(0)=0` (learned gate on the read's structure/magnitude,
   e.g. `g = sigmoid(w·s(read) + b)` initialized so `g(∅)≈0`). More capacity, one more thing to train.

Keep ONE shared `f` (and one shared `g`) over all slots — never per-slot (that's BALL_SLOT in disguise).
Query from slot content. Multi-head shared only if Stage 2 shows a capacity ceiling.

## DISCIPLINE
- Field = banked full-scene conv residual. Frozen binder/predictor/encoder; train only the (gated)
  shared coupling. Pixels-only model path; true state eval-only. No naming/region/appearance constants.

## STAGE 0 — sanity: the gate property holds
Confirm by construction + measurement: a slot whose field read is empty produces ~0 correction
(`‖corr_k‖ ≈ 0` for the paddle/static slots on non-contact reads). If not, the gate isn't zeroing —
fix the formulation before training. Artifact: `results/gen3_gate_sanity.npz`.

## STAGE 1 — train the gated shared coupling
Subtractive form first. Train only `f` (and `g` if multiplicative), frozen core, decorrelated data.

## STAGE 2 — gates (identical to rung-3; this is the bar)
- **ROUTING (emergent):** per-slot correction argmax lands on the **BALL slot ≥ 90%** of contact cases,
  ball-slot correction ≫ paddle/static — decisively inverting the Stage-0 mis-route (2.21→ball-dominant).
  No naming used anywhere.
- **NO-REGRESSION (mandatory):** bounce present-bounce ≥ 0.88 (banked 0.91), ghost ≤ 0.06, and
  **slot-reliance ≥ 33–35×** (freeing routing must not make slots decorative or leak entity dynamics
  into the field).
- Pre-registered: routing-argmax-on-ball ≥ 90% AND both no-regression checks hold → **rung 3 done**.

## STAGE 3 — fail triage (cheap-first, only if it still mis-routes)
1. **Substrate check:** is the paddle's field read actually ~0? If it reads non-zero structure, the
   field isn't differential there → field-construction issue, not routing. Fix there.
2. **Speed-σ aperture as a routing lever** (ball earns a sharp read by moving) — measurable on Breakout
   as routing, distinct from the parked SNR question. From `claude_code_focus_v2_speed_sigma.md`.
3. **Learned cross-attention slots→field cells** (NRI/STN) — heaviest, most general; only if 1–2 fail.
Capacity-limited → multi-head shared, never per-slot.

## STAGE 4 — bank + close rung 2 (only on a Stage-2 pass)
Coupling now fully de-scaffolded (no BALL_SLOT). Run the close-out (all measurable now):
- **de-privilege initial field** (build the rollout's initial field from pixels — last `# RUNG-2`
  core.bricks read) + deployed-path audit clean;
- **closed-loop clearing-rate** (10–14 bricks/1k ticks) — also the write's behavioral proxy;
- **BFO residual receipt** (`bfo_scorecard_breakout_residual.{md,json}`, brick ENCODED+USED, emergent
  routing).
Then **declare rung 2 DONE** (STATUS.md: routing-argmax + no-regression numbers), `GEN3_ROUTING_REPORT.md`
+ RESEARCH_LOG entry, update `architecture.html` (field block → routing emergent ✓, drop BALL_SLOT rows).
STATUS: **architecture port-ready → next is the game-#2 portability test** (the real generalization claim).

## Guardrails
- One shared (gated) function over all slots; never per-slot heads.
- `gate(0)=0` exactly — verify Stage 0 before training.
- Slot-reliance no-regression mandatory; query from slot content; no naming/region/appearance constants.
- HOLD at the Stage-2 verdict before the close-out.

## Artifacts
`jepa/gen3_gated_coupling.py` · `results/gen3_gate_sanity.npz` · `results/gen3_routing_gate.npz`
(per-slot argmax, bounce, ghost, slot-reliance) · then close-out artifacts as in
`claude_code_GEN3_routing.md`. New training = only the gated shared coupling; everything else frozen.
