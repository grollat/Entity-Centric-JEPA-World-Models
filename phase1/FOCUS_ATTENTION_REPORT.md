# Learned focal attention — can the "focus" emerge? HONEST NEGATIVE (across 3 variants)

## Verdict
**The focus did NOT emerge.** Replacing the hand-designed 3×3 position-indexed occupancy read
(`BrickField.local_read`, masked to the brick region, hardwired to the ball slot) with a shared
learned attention over the 6×8 field — applied to every slot, no naming, no region mask — fails to
recover the fixed window's behavior across **three** training variants. It collapses to an **averaging
shortcut** that ~matches present-bounce but structurally fails the ghost gate, and **never localizes to
the ball's collision cell**. The fixed read encodes load-bearing individuation a generic attention did
not discover here.

## Results (27,612 held-out sparse-board cases; one thing changed vs v2.1 — the read)
| variant | present-bounce | ghost (↓, bar 0.05) | attn entropy /3.87 | focus mass on TRUE cell | spec slot (argmax inj) |
|---|---|---|---|---|---|
| **fixed-window v2.1 (ref)** | **0.79** | **0.044** | — (the 3×3) | window = the right cells | ball |
| learned, vanilla | 0.76 | 0.358 | 3.65 (diffuse) | 1× base | s0 0.52 (ball, weak) |
| learned, + locality prior | 0.78 | 0.216 | 2.69 | 1× base | s1 0.95 (paddle, WRONG) |
| learned, + sharp window + broken zero-init | 0.73 | 0.230 | 2.40 | **1× base** | s1 0.79 (paddle, WRONG) |
- **Upside probe (fast balls, relevant cell >1 ahead):** learned 0.71–0.78 ≤ fixed 0.87 — NO upside;
  trajectory-awareness did not materialize.
- **Gate-1 localization (now MEASURED, not free):** irrelevant-inj / relevant-inj ≈ 0.66–1.04 — the
  injection LEAKS broadly; with no region mask the model did not learn the region. Honest finding: the
  region prior was load-bearing.

## Why it fails (mechanism, robust across variants)
- **Averaging shortcut.** A diffuse read returns ~mean occupancy over the whole field ("are there
  bricks somewhere → reverse"). That roughly passes present-bounce but **cannot pass ghost**: it can't
  tell that the ball's *specific* cell is empty while other bricks remain. Entropy even *rose* over
  training in the vanilla run (3.33→3.65) — the loss landscape actively prefers averaging.
- **The center never tracks the ball's cell.** Focus mass on the true collision cell stays at **1×
  base in all three variants**, including the sharp one with a forced tight window and a learned center
  fed from the slot. So the slot→cell map is simply not learned by the prediction+gate objective.
- **Representable, but not optimized-for.** Position decodes from the ball slot at **R²1.00** (BFO
  scorecard), so a center head *could* localize — this is a **loss-landscape / optimization failure,
  not a representational one**. The averaging (and a spurious paddle-slot routing) is a strong attractor.
- **Specialization mis-emerged.** Undifferentiated application put the largest injection on the
  *paddle* slot (s1), not the ball (s0), in both prior-equipped variants — the bricks-interactor role
  was not correctly discovered.

## What this localizes (the value of the negative)
The position-indexed local read is **not** a removable convenience — it is a genuine inductive-bias
contribution: it *gives* the ball position, reads a *tight* window at the *right* cell, and targets the
*ball* slot. A generic learned attention with prediction+gate pressure (even with a locality prior and
a forced sharp window) does not recover any of those three. "Attend to the few bricks that matter" does
not fall out for free; emergent focal individuation is an open problem, and the obstacle is the
training objective's averaging attractor, not the slot's information content.

## Interventions tried (and that they did NOT rescue it)
1. **Vanilla QKV** over the field, zero-init injection → diffuse, ghost 0.358.
2. **+ soft locality prior** (learned per-slot center + Gaussian bias, learnable σ) → entropy 3.65→2.69,
   ghost 0.358→0.216, but focus still 1× base, specialization went to the wrong slot.
3. **+ sharp fixed window (σ=0.22) + broken zero-init** (small inj init so the center learns from step 0)
   → entropy 2.40, ghost 0.230, focus STILL 1× base. Isolates that it is not just the zero-init slow start.

## Honest next options (NOT auto-started — grollat's call)
- **(a) Break the averaging attractor with auxiliary self-supervision** that rewards localization
  (e.g., an aux loss predicting *which* cell breaks from the focus read) — closest to "make focus
  emerge," still no given position.
- **(b) Hard top-k / pointer read** at the slot's *decoded* position — but that re-imports the
  position-indexing this rung is trying to make emergent; only a partial win.
- **(c) Accept the fixed read as a load-bearing prior** and proceed to the next rung (induce the brick
  field from pixels), recording emergent focus as unsolved here.

## Artifacts
`jepa/g2b_focus.py` (FocalAttention + 3 variants + gate suite + measured gate-1 + focus-correctness +
speed split); `results/focus_attention.npz` (last = sharp); train logs `results/focus_{train,loc_train,sharp_train}.log`.
Reference: fixed-window v2.1 (`jepa/g2b_v2.1.pt`) scored on the same held-out cases.
