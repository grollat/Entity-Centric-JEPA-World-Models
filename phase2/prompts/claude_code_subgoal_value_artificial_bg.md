# Claude Code — Sub-goal value (artificial basal ganglia): TEST the decomposition, VISUALIZE the plan, Combat-first

**Role split:** this is the spec; you implement. This builds and tests the hierarchical/sub-goal value proposed for
Combat (E1 in `claude_code_combat_perceived_investigation.md`) and generalizes it. Goal is not "make Combat win" —
it is to **measure whether decomposing the value into sub-goals adds a capability the flat value lacks**, and to
**make the resulting plan legible** (watch the agent break off → close → aim → fire). Combat first, then extend.

## The mechanism — a small "artificial basal ganglia" (biological framing; the CODE stays game-general)
Keep the existing multi-channel value; ADD a nested sub-goal layer. Two orthogonal decompositions, nested:
- **OUTER — reward-type channels (kept):** the existing `MultiChannel` (k-means on reward magnitudes → threat /
  progress / …). This is the appetitive/aversive split; it is what complex games with rich reward pools need. Do not
  remove it.
- **INNER — sub-goals per channel (new):** reward-predictive milestones. **Discover them, do not hand-code them:**
  cluster the controller-STATE vectors in the ~H frames *before* each reward event, per channel (states before a
  +reward of that channel = "sub-wins"; before a −reward = "sub-losses"). Reuse the k-means machinery; the cluster
  centroids are sub-goal prototypes `c_{i,j}`. Achievement `Φ_{i,j}(s) = exp(−‖s−c_{i,j}‖²/σ²)` (σ = median pairwise
  distance, measured — no hand constant).
- **Dense credit (potential-based shaping):** each sub-goal emits `r = γΦ(s') − Φ(s)`. This is potential-based
  shaping → **policy-invariant** (densifies learning, cannot by itself invent/ bias a strategy). Assert this property
  in the report; it is why the oracle-state test below is decisive.
- **Model-based predictive credit (what makes it planning, not just shaping):** roll a forward model of the state
  (`s,a→s'`; learn a small one, or reuse the world-model predictor where it applies) K steps and credit the sub-goal
  the rollout is HEADING toward (Φ along the rollout), so a maneuver gets credit before the milestone is reached —
  this is what lets a *non-monotonic* plan (break off first) score. Same idea as the counterfactual objective,
  retargeted to "progress toward sub-goal i."
- **Winner-take-all selector (the interpretable part):** each frame, the ACTIVE sub-goal = argmax over the sub-goal
  advantages (disinhibition / one-at-a-time). This drives nothing game-specific — it is a read-out that makes the
  plan legible and conditions the policy. Per-sub-goal horizons are MEASURED (like the existing per-channel horizons:
  approach = long, aim = short).
- **Value / policy:** `V = Σ_channels [ terminal channel value + Σ_j Φ_{i,j} sub-goal value ]`; AWR policy trained on
  the combined advantage. Extend the existing `MultiChannel` / `train_value` / `train_policy` — one code path.

Biology (motivation only, keep out of the code): parallel appetitive/aversive value = channels; disinhibitory WTA
selector over learned behavioral chunks = sub-goals (Graybiel striatal action-chunking); the Haber striatal spiral
(limbic→associative→motor) = the nesting reward-type→sub-goal→action. It is value-gated selection among chunks, no
deliberative search = hierarchical planning without reasoning. Do NOT invoke the outdated "triune/reptilian brain."

## GOVERNING RULES
- **Discovered, not hand-coded.** No game name and no literal "approach/aim/flee" on the model path — sub-goals fall
  out of the clustering. You MAY *label* a prototype post-hoc (decode what it corresponds to, eval-only) for the
  visualization, but the mechanism never names it.
- **This tests the VALUE, so run on the clean/ORACLE state** (the E1 venue — isolates the value from the 31°
  perception wall, which is the separate precision track E2). Oracle state here = a diagnostic scaffold, not the
  deployed target.
- **One code path; capabilities additive.** Extend `MultiChannel`; the flat value must remain reachable (sub-goals
  off = today's model, bit-identical) so the ablation is clean and dense-reward games can't regress.
- **No hand constants.** Cluster count, σ, per-sub-goal horizons, rollout K — measured or swept, asserted in the report.
- **All-5 non-reg after any shared change** (`full_architecture/nonreg.py` + the perceived controller): the
  dense-reward games (Pong/Breakout/SI/Pac-Man) must match-or-beat baseline. Adding sub-goals must not break the
  multi-channel's parallel-action strength. A gain on Combat bought with any regression does not count.

## PHASE A — Combat: test the decomposition + visualize the plan.

**A1 — Discover sub-goals.** Cluster pre-±reward oracle-state vectors per channel → prototypes. Report how many are
meaningful and, for interpretation only, decode each (distance / relative-bearing / threat) — e.g. does one prototype
correspond to "in range + aimed"? Coherent clusters ⇒ proceed; noise ⇒ the state doesn't support sub-goals (report).

**A2 — Build the nested value** (channels + sub-goal potentials + potential shaping + model-based predictive credit +
WTA selector + measured per-sub-goal horizons). Train the AWR policy on the combined advantage, oracle state.

**A3 — THE DECOMPOSITION TEST (this is the deliverable, not the win-rate).** Ablation ladder, oracle Combat, report
win% + value std for each (flat baseline = 62% / std≈0.01):
1. flat multi-channel (today) — baseline.
2. + sub-goal potential shaping (observed only).
3. + model-based predictive sub-goal credit (the non-monotonic enabler).
4. + WTA-selector-conditioned policy (full artificial-BG).
Plus the **precision control (E2):** flat value on the PERCEIVED state with true heading swapped in (eval-only). The
verdict: does the decomposition lift oracle Combat above the flat 62% and un-collapse the value (std ≫ 0.01)? If
yes ⇒ capacity was the lever (the hypothesis holds). If the decomposition does NOT beat flat but E2 does ⇒ precision
was the lever, report it honestly and stop — the decomposition is not the fix.

**A4 — VISUALIZE THE PLAN (required).** Produce, for a few Combat episodes:
- an **overlay GIF**: each frame annotated with the ACTIVE sub-goal (WTA read-out, post-hoc label), the sub-goal
  potential bars, the value channels, and the chosen action — so one can WATCH the plan: break off → close → aim →
  fire, with the selector switching.
- a **timeline plot**: the sub-goal potentials Φ over an episode (approach rising, then aim, then the terminal hit)
  overlaid on the flat value (≈0 until the end) — the credit-signal contrast.
This is also a VALIDATION: a legible, sequential plan = real hierarchy; a thrashing selector = the sub-goals aren't
meaningful (report which).

**Phase-A gate:** decomposition beats flat on oracle Combat **and** value un-collapses **and** the plan is legible &
sequential → proceed to Phase B. Otherwise report the honest verdict (capacity vs precision) and stop.

## PHASE B — Extend to the other games (generality + NO REGRESSION).
Run the SAME code (sub-goals re-discovered per game, no hand-coding) on Pac-Man, Space Invaders, Pong, Breakout,
oracle state.
- **Generality:** the discovery + nesting must work unchanged; report the sub-goals found per game (Pac-Man should
  surface especially legible ones — approach-pellet / flee-ghost / hunt-frightened-ghost after a power-pellet).
- **No regression (hard gate):** the all-5 non-reg (oracle + perceived) must match-or-beat baseline — the dense-reward
  games keep their win%. If sub-goals help Combat but dent SI/Pac-Man, the nesting is wrong; fix so sub-goals are
  inert where the flat dense-reward value already suffices.
- **Visualize** the plan on Pac-Man too (the selector switching approach↔flee↔hunt is the clearest demo of the
  artificial-BG idea).

## Persist
`PHASE_SUBGOAL_REPORT.md` (or a `subgoal_value/` folder): A1 discovered sub-goals + decoded meaning, A3 ablation
table (win% + std, all four rungs + the E2 control), the Phase-A visualizations, B generality + the all-5 non-reg
before/after, and the plan GIFs. Sync `paper/full_architecture_reference.tex` (a Planner subsection: the artificial-BG
value, the ablation, the plan visualization) + memory ([[artificial-basal-ganglia-value]],
[[multichannel-value-firing-passivity]], [[combat-localization-master-lever]]). **Honest outcomes are results:** a
clean "the decomposition adds a legible, sequential plan and beats flat" is the headline; a clean "it doesn't beat
flat → precision, not capacity, is the Combat wall" is equally publishable. Do not force either.
