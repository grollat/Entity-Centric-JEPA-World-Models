# Claude Code — Learned focal attention: can the "focus" EMERGE instead of being specified?

## The one change (and the scope discipline)
The 3×3 position-indexed occupancy read at the ball (`BrickField.local_read`) is a **hardcoded
focus** — it individuates "the bricks near the ball" by a fixed window we chose. This rung tests
whether that focus can **emerge**: replace the fixed window with a **learned attention over the
background occupancy field, gated by the ball**, and check it matches/beats the fixed window on the
*same* brick-collision gates. **Exactly ONE thing changes — the read mechanism.** Everything else
(Form-B injection, frozen core, decorrelated data, the v2.1 gates) is identical, so a result
localizes. Do **NOT** build the full dynamic-individuation architecture (transient focus slots,
background-field slot, continuant/occurrent split) here — that's the arc this is the first rung of.

## The mechanism (UNDIFFERENTIATED — applied to every slot, no naming)
- **OLD:** `local_read(O, bx, by)` = `grid_sample` a fixed 3×3 neighborhood at a slot's grid cell →
  9-vector → Form-B inject. (And the v2.1 code hardcoded this to `BALL_SLOT` — that is the
  specialization we are removing.)
- **NEW:** ONE shared learned attention module applied to **every slot symmetrically**:
  - for each slot k: **query** = `MLP(z_k)` (include velocity from `z0,z1` so focus can be
    trajectory-aware, not just position-local) — *same module weights for all slots*;
  - **keys** = a per-cell positional embedding of the 6×8 field (learned or fixed sinusoidal);
  - **values** = each cell's occupancy (concatenated with its positional embedding);
  - attention over the 48 cells → a focus read → Form-B inject into **slot k's own** predictor input,
    **with NO region mask** — injection runs for every slot at every position; **zero-init** so it
    starts at the frozen-core no-op and departs only where it lowers prediction error; predictor FROZEN.
- **No slot is named AND no region is given.** No `BALL_SLOT`/`PADDLE_SLOT` (comments only), no
  `in_brick_region` gating. The model must learn BOTH *which* slot uses brick info AND *where/when* it
  is relevant — inject useful occupancy where a slot's next state depends on bricks, inject ~null
  everywhere else. The prediction loss supplies the pressure (irrelevant injection raises error).
- **What still emerges vs what's still given (be precise):** after this change, slot-specialization
  (*which* slot) and relevance (*where/when*) EMERGE. Still given: the brick field's existence and 6×8
  extent (the occupancy grid forming the attention keys/values) — that's the NEXT rung (induce the
  field from pixels). Claim "specialization + relevance emerge," not "fully general," until then.

## Locked (unchanged from v2.1)
Form-B injection into **each slot's** predictor input (shared module, zero-init, NO region mask);
predictor FROZEN (train only the attention module + injection); decorrelated sparse-board data; the
v2.1 gate suite. NOTE: with no region mask, gate-1 (no-regression) is no longer free — it becomes a
*measured* test of whether the model learned to localize the injection (see Gates).

## Prechecks (cheap, before banking)
- **Concentration:** is the learned attention **low-entropy** (focuses on a few cells) or **diffuse**
  (spreads over many → it's averaging, the exact thing focus is meant to avoid)? Report attention
  entropy vs a uniform baseline. Diffuse ⇒ focus did not emerge.
- **Trainability:** try with and without a soft spatial-locality prior on the attention at init;
  report which one trains (does it need a starting bias toward locality, or learn it?).

## Gates (vs the FIXED-WINDOW v2.1 baseline — the bar is "emerge ≥ specified")
| gate | learned focus | fixed-window ref | reading |
|---|---|---|---|
| present-bounce | ? | **0.81** | match or beat |
| ghost | ? | **0.04** | ≤ |
| gate-4 rollout traj err | ? | **11.9px** (< 18.5 tol) | ≤ |
| **gate-1 LOCALIZATION (now MEASURED, not free)** | injection ‖·‖ where bricks are irrelevant (non-brick slots / open space) ÷ in-relevant-region ‖·‖ | (was 0 by construction) | ~0 ⇒ the model LEARNED the region; large ⇒ it leaks and corrupts the core (region prior was load-bearing — honest finding) |
| **FOCUS correctness** | attention mass on the TRUE collision cell vs base rate | (fixed window = the 3×3) | does the focus land on the right cells? |

## Reading (localize)
- Learned ≈ or > fixed on all gates **AND** attention concentrates on the collision cell ⇒ **the
  focus EMERGED** (not specified) — the first piece of learned individuation.
- Learned < fixed ⇒ the fixed window encodes a useful prior the attention didn't recover; localize
  with the prechecks (diffuse? not trajectory-aware? training instability?).
- **SPECIALIZATION-EMERGES check (the point of undifferentiated application):** post-hoc, by
  correlation (the BFO-scorecard method, NOT by assignment), confirm the brick-focus became
  informative for the slot that behaves like the ball and ~null for the others — i.e. the
  bricks-interactor role was *discovered*, not built. Report per-slot focus-usefulness (does ablating
  each slot's focus change its prediction?) and which slot's focus correlates with brick events.
- **The upside probe:** does learned focus **BEAT** fixed on **fast-ball** cases, where the relevant
  cell is >1 ahead — beyond the fixed 3×3? A trajectory-aware learned focus can attend down the
  predicted path where the fixed window structurally can't. Report all gates split by ball speed.

## Do NOT
- Do NOT name slots in the mechanism — no `BALL_SLOT`/`PADDLE_SLOT` in the focal-attention/injection
  code (comments only). Apply the shared module to every slot; recover identity post-hoc by correlation.
- Do NOT use `in_brick_region` (or any hand-given region) to gate the injection — the model must learn
  *where* the interaction is relevant. Removing it is the point; gate-1 then measures whether it did.
- Do NOT build transient focus slots / a background-field slot / the dynamic-individuation system —
  this rung is ONLY the read mechanism (one localizable change).
- Do NOT feed the true collision cell to the attention — relevance must be discovered from the slot
  state; the true cell is eval-only, for the focus-correctness probe.
- Keep the predictor frozen, the data decorrelated, every gate per-case.

## Persist
`results/focus_attention.npz`: per-case present-bounce / ghost / gate-4, attention entropy,
attention-mass-on-true-cell, **all split by ball speed**, plus the learned-vs-fixed comparison and a
few attention heatmaps (predicted focus over the field at collision moments).

## Transferable result this rung banks
If focus emerges ≥ the fixed window: the position-indexed local read — a hand-designed individuation —
is replaceable by a **learned, ball-gated focal attention**, i.e. the model decides *which* background
elements to individuate rather than being told. That's the first emergent piece of the "attend to the
few bricks that matter" mechanism. If it beats the window on fast balls, the learned focus is
trajectory-aware where a fixed window cannot be — a concrete reason the emergent version is not just
equal but better.
