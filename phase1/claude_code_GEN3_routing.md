# Claude Code — Rung 3: learned field routing (remove the BALL_SLOT pin)

## Why
The field coupling's last scaffold is the **BALL_SLOT hardwiring** — the field is read at the ball's
position and the correction is injected into the ball slot, both by a named constant. Rung 3 makes
**"which entity queries the field" emerge** instead of being wired. This is:
- the **last scaffold removal** — after it the coupling is fully general (no entity named anywhere), so
  the architecture is **port-ready for the game-#2 test** (the real "general or just Breakout" answer);
- the **measurable** rung — unlike the precision-gated write, routing resolves to a clean number
  (does the ball's read win by argmax without being told).

It is also a known-hard problem: when routing was last freed it **mis-routed to the paddle (2.21 vs
1.07)** — the focus-v1 averaging/mis-routing mode. So this pass is gated on routing *emerging
correctly*, not just on removing the constant.

## Design principles (locked — do not deviate)
- **One SHARED interaction function over ALL slots.** No per-slot heads — putting identity in the
  weights is the same scaffold as BALL_SLOT, breaks permutation-equivariance, and fixes the slot count
  (won't port). Same weights applied to every slot.
- **Query from slot CONTENT.** Each slot's field query is built from its own latent + position. Identity
  already lives in slot content (set at binding by motion / action-responsiveness) — the coupling
  *reads* it, never re-encodes it.
- **Multi-head if capacity is short** — H shared heads, each over all slots. Never per-slot.
- **Routing EMERGES** — the ball's read dominates by argmax without being named. The differential
  full-scene residual is the substrate that should make this work: empty/static cells read ~0, so slots
  far from bricks contribute ~0 and the ball (entering brick territory, moving) dominates.

## DISCIPLINE
- Field = the banked full-scene conv residual. Frozen binder/predictor/encoder; train ONLY the shared
  coupling. Pixels-only on the model path; true state eval-only.
- No `BALL_SLOT` / no slot-naming / no region mask / no appearance constants anywhere in the new path.
- Pre-registered gates; cheap-first escalation; HOLD before banking.

## STAGE 0 — reproduce the failure to beat (zero/low build)
On the current full-scene field, free the routing naively (apply the existing coupling to every slot,
read at each slot's own position) and re-measure the per-slot correction magnitude on contact cases.
Confirm the mis-routing baseline (expected: paddle ≳ ball, the 2.21-vs-1.07 mode). This is the number
Stage 2 must invert. Artifact: `results/gen3_misroute_baseline.npz`.

## STAGE 1 — shared per-slot coupling (simplest emergent routing)
Replace the BALL_SLOT-pinned injection with the **same shared coupling applied to every slot**:
- for each slot k: read the field 3×3 at slot k's OWN position (the validated continuous read),
  `corr_k = shared_fn([z_k, read_k])`, add to slot k. Shared weights across k; no region mask.
- The predictor then rolls the per-slot-corrected slot set as usual.
- Train only `shared_fn`, frozen core, on the decorrelated data. Keep it minimal first (single shared
  function); add multi-head only if Stage 2 shows a capacity ceiling.

## STAGE 2 — gates
- **ROUTING (the rung-3 gate, emergent):** per-slot correction magnitude on contact cases — **argmax
  must land on the BALL slot** in ≥ ~90% of contact cases, with ball-slot correction ≫ paddle/static
  (decisively inverting the Stage-0 mis-routing). No naming used anywhere — the dominance must emerge.
- **NO-REGRESSION (mandatory):** with routing freed,
  - bounce present-bounce ≥ 0.88 (banked 0.91), ghost ≤ 0.06 — the read→entity bounce must survive;
  - **slot-reliance ≥ 33–35×** (the probe) — freeing routing must NOT let the predictor read entity
    dynamics off the field or make slots decorative. This is the key guard.
- Pre-registered: routing-argmax-on-ball ≥ 90% AND both no-regression checks hold → **rung 3 done**.

## STAGE 3 — fail triage (pre-committed, cheap-first)
If routing still mis-emerges (paddle/static wins, or diffuse):
1. **Check the substrate first:** is the paddle's field read actually ~0? (the differential full-scene
   residual should zero empty reads). If the paddle reads non-zero structure, the field isn't
   differential enough there → that's a field-construction issue, not a routing one.
2. **Speed-σ aperture as a ROUTING lever:** make the read aperture shrink with slot speed — the ball
   earns a sharp, confident read by moving; static/paddle slots get broad/blunt reads. NOTE: this is a
   *routing* test (does argmax move to the ball), which IS measurable on Breakout — distinct from the
   parked SNR question (whether focus improves capability under noise). Pull from
   `claude_code_focus_v2_speed_sigma.md`.
3. **Learned cross-attention slot→field (NRI/STN-style):** the heaviest, most general — an explicit
   learned attention over (slots, field cells) so *which* slot queries *which* field is inferred. Only
   if 1–2 don't route. Report before building.
If capacity-limited (shared_fn can't represent the interaction richly) → **multi-head shared** (H heads
over all slots), never per-slot.

## STAGE 4 — bank + close rung 2
If routing emerges + no-regression holds, the coupling is **fully de-scaffolded (no BALL_SLOT)**. Then
run the remaining rung-2 close-out (these are now all measurable/bankable):
- **de-privilege the initial field** — build the rollout's initial field from pixels (the last
  `# RUNG-2` core.bricks read), re-run the deployed-path audit (INFERENCE clean);
- **closed-loop clearing-rate** on the fully-de-scaffolded model (10–14 bricks/1k ticks) — also the
  write's behavioral proxy;
- **BFO residual receipt** — `bfo_scorecard_breakout_residual.{md,json}`, brick continuant ENCODED+USED
  with no hand grid and emergent routing.
Then **declare rung 2 DONE** in STATUS.md (quote the routing-argmax + no-regression numbers), write
`GEN3_ROUTING_REPORT.md` + RESEARCH_LOG entry, update `architecture.html` (field block → routing
emergent ✓, drop the BALL_SLOT scaffold rows). Note in STATUS: **architecture now port-ready → next is
the game-#2 portability test** (the real generalization claim).

## Guardrails
- Shared function over all slots ONLY — never per-slot heads (that's BALL_SLOT in disguise).
- Query from slot content; no naming/region/appearance constants in the new path.
- Slot-reliance no-regression is mandatory — routing freed must keep slots load-bearing.
- Cheap-first escalation (substrate → speed-σ → learned attention); don't jump to cross-attention.
- HOLD at the Stage-2 verdict before the close-out; don't bundle de-privilege/BFO until routing passes.

## Artifacts
`jepa/gen3_routing.py` · `results/gen3_misroute_baseline.npz` · `results/gen3_routing_gate.npz`
(per-slot argmax, bounce, ghost, slot-reliance) · then (close-out) `results/privileged_feeds.txt`
(updated), `results/gen3_winsweep.gif`, `results/bfo_scorecard_breakout_residual.{md,json}` ·
`GEN3_ROUTING_REPORT.md`. New training = only the shared coupling; everything else frozen.
