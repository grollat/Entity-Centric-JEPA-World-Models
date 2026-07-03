# Claude Code — GEN2 field construction: subtraction vs full-scene, settle it by measurement

## The question
The entity-mask (zeroing the entity neighbourhood to define the residual field) keeps fighting the
read at the contact zone (the hole problem that confounded writeability). The mask exists to enforce
**factorization** — keep entity info OUT of the field so the predictor is forced to route entity
dynamics through the SLOTS, not read them off a global map. The open question: is hard subtraction the
only way to get that factorization, or can the field be (nearly) the whole scene without the slots
going decorative? Test it instead of arguing it.

**Two axes every variant is scored on (this is the whole design):**
- **Capability** — does it produce the dynamics? present-bounce, ghost, AND a *proper* writeability
  measurement (the entered cell, un-confounded). The point of revisiting the field is the contact hole
  blocking writeability, so writeability is a first-class gate here, not an afterthought.
- **Factorization (slot-reliance)** — does entity info still flow through the slots? **Ablate the slots
  (zero them) → prediction must collapse** (ball-position error explodes). If prediction barely degrades
  with slots zeroed, the predictor is reading the entity off the field and the slots are decorative =
  the entity-centric thesis is dead for that variant, regardless of how good the bounce looks.

## What's fixed this pass (one variable at a time)
- Changing ONLY the **field construction** (what `O` is). The 3×3 continuous read (validated) and the
  injection site stay. Routing stays **pinned to the ball slot** (rung-3, not this pass).
- Frozen binder/predictor/encoder; train only the small coupling (+ a bottleneck for V1, + reuse the
  existing decoder for V2). Pixels-only on the model path; true state eval-only.

## Ordering rationale (why this order is optimal)
All three variants eliminate the contact hole; they differ in **build cost** and **factorization
risk**, and the *same* slot-reliance probe decides each. So: run the zero-build calibration first, then
the cheapest variant that could outright win, escalating only on failure. Stop at the first variant
that clears BOTH axes; report the full table regardless.

| | field construction | hole? | factorization risk | build cost |
|---|---|---|---|---|
| **V3** | full conv residual map, **no masking**, raw 32ch | none | **high** (entity fully present in field) | trivial |
| **V1** | full map → **capacity bottleneck** to k≤4 ch | none | medium (too coarse to carry precise entity dynamics) | small |
| **V2** | entity **inpainted/suppressed** (reconstruct + complete, not zero) | none | low (keeps subtraction's guarantee, fills the hole) | high |
| (ref) | current hard zero-mask | **hole** | low | — |

## STAGE 0 — calibrate slot-reliance on the CURRENT model (zero build)
On the existing hard-subtraction coupling (bounce 0.88), run the slot-reliance ablation: zero the slots
→ measure prediction collapse; zero the field → measure bounce-specific degradation. Record the
**healthy** slot-reliance ratio. This is the yardstick every variant is compared against ("does V_x keep
slots as load-bearing as the current model?") and it confirms the premise before building anything.
Artifact: `results/gen2_slotreliance_baseline.npz`.

## STAGE 1 — V3: full-scene field, no masking (cheapest, most decisive)
Field `O` = the full conv residual map, entities NOT removed. Train the coupling (same 3×3 read).
Score both axes on the held-out set.
- **PASS (both axes):** present-bounce ≥ 0.88-on-this-harness, ghost ≤ 0.06, writeability R² measured
  and healthy, AND slot-reliance ≈ Stage-0 baseline (slots still collapse prediction when zeroed).
  → **simplest solution wins, STOP.** Bank: the mask was unnecessary; factorization survives full-scene.
- **LEAK (capability fine, factorization broken):** prediction barely degrades with slots zeroed → the
  predictor is cheating through the field. → the leak is real, a guarantee is needed → V1.
- Report the slot-reliance number either way — it's the headline result of the whole pass.

## STAGE 2 — V1: full-scene field through a capacity bottleneck (only if V3 leaked)
Field = full map → a learned projection to **k ≤ 4 channels** before the 3×3 read. The bottleneck
enforces factorization by *information capacity*: too coarse to carry sharp ball position/velocity, so
the predictor still must use the slot for entity dynamics, but rich enough for occupancy. Sweep
k ∈ {1,2,4}.
- **PASS:** both axes clear at some small k (slot-reliance back to ≈ baseline, capability holds). Pick
  the smallest k that passes. → **STOP**, bank the bottlenecked full-scene field (hole-free, no
  presence/absence assumption, factorization by capacity).
- **FAIL:** no k both keeps factorization AND preserves capability (e.g. k small enough to fix the leak
  kills the bounce) → V2.

## STAGE 3 — V2: inpaint/suppress the entity (only if V1 failed)
Keep the subtraction's factorization guarantee but remove the *hole*: instead of zeroing the entity
region, **inpaint** it — subtract the entity's reconstructed appearance (reuse the training decoder) and
fill the occluded background from the surround, so the brick under the ball survives. Read the 3×3 of
the completed field.
- **PASS:** capability (incl. writeability — the hole is gone) AND factorization (subtraction preserved
  → slot-reliance safe by construction). → bank the completed-residual field.
- **FAIL:** even completion can't recover writeability → the open item is not the hole but the
  coupling/target itself; escalate separately (report, don't patch).

## Decision summary to report (HOLD before banking)
One table: for V3 / V1(best k) / V2 and the baseline — present-bounce, ghost, **writeability R²**,
**slot-reliance ratio** (vs Stage-0 baseline). Plus the verdict: which field construction clears both
axes at the lowest cost. Name the winner; do not also start routing (rung 3) or closed-loop here.

## Guardrails
- The two-axis gate is non-negotiable: a variant that wins capability but fails slot-reliance is a
  FAIL (decorative slots = vacuous entity model). Never bank on the bounce alone.
- Pre-registered bars; stop at the first variant passing both; don't tune bars to a result.
- Routing pinned to ball slot; field construction is the only variable.
- Pixels-only on the model path; ground truth only inside the eval/gate.

## Artifacts
`jepa/gen2_field_factorization.py` · `results/gen2_slotreliance_baseline.npz` ·
`results/gen2_V3_fullscene.npz` · `results/gen2_V1_bottleneck.npz` (if run) ·
`results/gen2_V2_inpaint.npz` (if run). New training = only the small coupling (+ V1 bottleneck / V2
reuses the existing decoder); core frozen.
