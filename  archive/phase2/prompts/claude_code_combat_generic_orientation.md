# Claude Code — fix the generic controller on Combat: complete the state with orientation

**Diagnosis (audited).** In the all-games non-regression (`phase4/nonreg_allgames.py`), the generic controller
plays 3/4 but Combat sits at **8% < random 25%**. The cause is NOT scaffolding in the prior Combat result and
NOT an architecture wall — it is a **state-completeness gap**: the generic slot state omits the **orientation
channel** that Combat's rotate-and-aim control requires and that perception already provides.

Evidence: `gstate()` is `[eff_x, eff_y] + K×[dx, dy, vx, vy, presence]` — position/velocity only, **no heading**.
But Combat's effector is a tank that turns (LEFT/RIGHT = rotate) and fires along its heading, and the
data-generation heuristic `combat_heur` aims by reading `t.heading` (`atan2(o.y−t.y, o.x−t.x) − heading`). So the
policy is asked to clone aiming from a state that lacks the heading the aiming was computed from — structurally
impossible. Combat build-4 (`phase2/portability/combat_orientation_state.py`) already established this: agency-use
is starved (~0) until orientation is in the slot state; the Phase-3 6/12 controller was a *learned* policy over an
orientation-aware state (not a hand-aim). The generic state, built for the lateral games, simply dropped it.

## The fix (general, perception-only, one change)
Add orientation to the generic slot state in `gstate()` (and bump `SDIM`). Two features, both wrap-free:
1. **Effector heading**: append `[cos θ_eff, sin θ_eff]` (θ_eff = the effector's heading). Wrap-free, so no
   angle discontinuity.
2. **Per-slot relative bearing** (the aiming-critical feature): for each of the `K` slots, append
   `[cos Δ_k, sin Δ_k]` where `Δ_k = atan2(dy_k, dx_k) − θ_eff` is the turn needed to face slot `k`. This gives
   the policy exactly "how much must I rotate to aim at this entity."

Keep it **general, not Combat-specific**: for games with no meaningful rotation (Pong/Breakout/SI), set
`θ_eff` to a fixed convention (e.g. 0) so `[cos,sin]` are constant and the relative-bearing terms are inert —
harmless there, load-bearing in Combat. Source of `θ_eff`: in the diagnostic's oracle-entity state, use the
effector entity's `heading`; on the real deployed path it is the **M2 pose head** (`bind_cond(ori=)`), which is a
general perception output — note this in the code comment so the perception-only invariant is explicit.

## Validation
- **Combat recovers:** re-run `nonreg_allgames.py combat`. Expect Combat to clear the random floor (25%) and
  climb toward the heuristic / Phase-3 level (~40–50%). Report the new number vs the old 8% and vs random.
- **No regression (backward-compat):** re-run pong / breakout / space_invaders with the widened state — they do
  not rotate, so the added dims are ~constant and win-rates must hold (100 / 100 / ~58–72%). Report the table.
- **Attribute the residual honestly.** If Combat recovers but stalls below ~50%, that remaining gap is
  **leading a moving opponent** — the forward-dynamics capability deferred to Combat (the value-equivalence
  venue), *not* the orientation gap. Say which wall you're at. The bar for this fix is "orientation-in-state
  restores aim-and-fire → Combat beats random," not "Combat solved."
- Confirm the ONLY change is the state (gstate dims + SDIM + the value/policy input width) — no new mechanism, no
  Combat-specific branch, no hand aim on the deployed path.

## Persist
Update `NONREG_ALLGAMES.md` with the corrected Combat row and a one-line note: *Combat's generic-controller
failure was a state-completeness gap (missing the M2 orientation channel), fixed by adding effector heading +
per-slot relative bearing — a general perception feature, harmless to the lateral games; residual gap (if any) is
leading, the forward-dynamics thread.* Update memory. **Headline if it lands:** the generic control architecture
plays all four games once the state carries the orientation channel perception already provides — the earlier
Combat miss was a wiring omission, not a scaffold and not an architectural limit.
