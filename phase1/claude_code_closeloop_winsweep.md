# Claude Code — Close the loop: game-WIN competence sweep + GIF + self-play data

## What this is (and what it is NOT)
A **competence / robustness demonstration** plus **self-play data collection** — the working-agent
capstone. Win = **all bricks cleared**. This is NOT a necessity claim: winning Breakout is
reaction-solvable (G1b), so a REACTIVE baseline runs alongside to keep that honest. **Necessity stays
on the aiming probe** (WM 3 / reactive 0 on routed targets). Per the ordering decision: this closes the
working-agent loop; then GENERALIZATION (scaffold removal), then efficiency — do NOT continue into
those from here.

## Win condition
Win = the episode terminates with `bricks.sum() == 0` (board cleared) before lives are exhausted.
Loss = terminates on `lives == 0`, or hits a max-step cap without clearing. Use **normal
(non-endless) mode** so clearing ends the game. Cap episode length (e.g., a few thousand steps) and
count "not cleared within cap" as a loss — report it separately from a life-loss.

## Controllers (run all three on the SAME setups+seeds)
- **WM controller** = the G1b keep-alive MPC (`jepa/g1b_keepalive.py`): the model predicts the ball's
  crossing/trajectory, the paddle moves to intercept. Use the **COMBINED model** (frozen base +
  brick mutable-field `jepa/g2b_v2.1.pt` + english `jepa/g3b_english.pt`, disjoint masks). The
  **mutable field is load-bearing here**: as bricks clear, the rollout must stop bouncing off removed
  bricks to stay accurate in a depleting board — this is the brick capability doing real work in play,
  not just on the gate.
- **REACTIVE** = paddle-under-ball + constant-velocity extrapolation, no model (the discriminator).
- **RANDOM** = floor.

## Sweep (per cell: win-rate for all three, with n and a CI)
- **ball speed × paddle speed** (`act_ticks` 3/2/1 ≈ 12/8/4 px), on the default dense 6×8 board
  (win = clear all 48). Optionally a couple of smaller boards (fewer rows) as additional "simple
  setups."
- N games per cell (e.g., 50), fixed seeds for reproducibility.
- **Report the regime boundary honestly.** G1b found a slow-paddle regime where even the tracker
  collapses (unwinnable for everyone). Report where the WM wins and where it doesn't — do NOT claim
  "wins all setups."

## Reading (pre-registered)
- **WM win-rate high across the reachable regime ⇒ competent working agent** (the demo's point).
- **WM ≈ REACTIVE (expected) ⇒ winning is reaction-solvable ⇒ competence, NOT necessity.** State this
  explicitly in the report; necessity remains the aiming 3-0.
- **Watch the "last brick."** Pure keep-alive may clear the bulk fast but stall on the final
  hard-to-reach brick(s). If WM clears the last brick where REACTIVE stalls, flag it — that would be a
  *natural, in-game* discriminating setup (more ecologically valid than the constructed chosen-brick
  aiming). Don't engineer for it; just measure steps-to-last-brick and whether WM > reactive there.

## Artifacts
- **GIFs**: render ≥1 winning game with the model's **predicted ball trajectory overlaid** on the
  real play (`breakout_sim/render.py` / `viz` + the `results/g1b_prediction.gif` template). Resolve
  predicted-vs-true legend/horizon **from the saved arrays, not by eye**. Save a loss too, for honesty.
- **Self-play DATA**: save every game (win AND loss) as a record (seed + action trace — the tiny
  replayable format) to `data/records_selfplay/`. This is forward-looking: on-policy play data is what
  the scaffold-removal ladder (unsupervised binding) and the eventual sample-efficiency comparison
  will consume.
- `results/g3b_winsweep.npz`: per-game (setup, seed, controller, win/loss, bricks_cleared, steps,
  steps-to-last-brick).

## Do NOT
- Do NOT claim necessity from winning — it's reaction-solvable; necessity = the aiming probe.
- Do NOT claim "wins all setups" — report the regime boundary with n + CI and the unwinnable cells.
- Do NOT proceed into scaffold-removal or the efficiency curve from this prompt; this only closes the
  working-agent loop. GENERALIZATION (GENERALIZATION_ROADMAP.md) is the next, separate phase.

## Next (after this lands)
Working-agent loop closed = competent win-sweep + necessity-in-kind (aiming, optionally firmed with
more episodes) + banked self-play data. Then start the removal ladder, measuring "same performance" on
THIS win-sweep + the per-entity prediction gates, scaffold by scaffold.
