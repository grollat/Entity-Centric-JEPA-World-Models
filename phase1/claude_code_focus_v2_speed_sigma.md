# Claude Code — CORRECTION/EXTENSION to the GEN1c run: focal read v2 (speed-modulated σ, anchored center)

**This amends `claude_code_GEN1c_transporter_foldin.md`, which is already in flight. Do NOT restart
or reorder GEN1c.** Stages 0–6 and their bars are unchanged and remain first. This file (a) lifts the
"do NOT start the focal-attention fork" guardrail AFTER Stage 6 banking, replacing it with the
follow-on below, and (b) resolves the fork: not (a)/(b)/(c) from FOCUS_ATTENTION_REPORT.md but a new
**option (d)** that subsumes (b) without naming any slot.

## The idea (grollat, 2026-06-12) and why it survives the v1 negative
The fixed 3×3 read is load-bearing because it supplies three things: WHERE (ball position), HOW WIDE
(tight window), WHO (ball slot). v1 tried to make all three emerge from prediction+gate loss and hit
the averaging attractor. Option (d) instead derives all three from **self-derived physical signals**,
no privileged data, no slot naming, no region mask:

- **WHERE — anchored center:** each slot's read is centered on its OWN tracked position (the
  TransporterSeed track from GEN1c teacher-forced; the pseudo-label readout during rollout). This is
  fork option (b)'s mechanism, legitimate under the generalization rule: position from pixels, not sim.
- **HOW WIDE — speed-modulated σ (the new piece):** σ_i shrinks with the slot's speed. Fast movers
  have spatially sharp, imminent interaction loci; static slots get broad low-stakes context reads.
  `σ_i = σ_min + (σ_max − σ_min) · exp(−|v_i| / v0)`.
- **WHO — nobody is named:** every slot gets the identical mechanism; the ball-slot behavior emerges
  because it is the thing that moves. Routing comes from dynamics, not from `BALL_SLOT`.

**The decisive lesson encoded here:** v1's variant 3 already forced a sharp window and STILL failed
(focus mass 1× base) — width alone does not fix the center. So (d) is only run with the anchored
center; a sharp-but-free center is a CONTROL, not a candidate.

## Sequencing & dependencies
Run order: GEN1c Stages 0–6 → bank → THEN this (call it **Stage F**). Hard dependencies from GEN1c:
`TransporterSeed` tracks (center + speed source) and the pseudo-label `Rball` (rollout center). If
GEN1c Stage 3 ended on the FAIL branch ("rung 1 blocked"), STOP here too — this extension assumes a
working pixels-only track.

## STAGE F0 — build `FocalReadV2` (`jepa/g2b_focus_v2.py`)
Per slot i, per step: Gaussian window over the 6×8 field cells, center c_i, width σ_i; read
`r_i = Σ_cells w(c_i, σ_i) · occ`; inject via a shared zero-init projection added to slot i's
predictor input (same injection machinery as v1; weights SHARED across slots — no per-slot params
that could re-encode identity).
- **Center c_i:** teacher-forced = TransporterSeed track for slot i, mapped to field coords;
  rollout = pseudo-label readout on the rolled slot. The c_i→field-coords map reuses the GEN1c
  pixels-only calibration. c_i is an INPUT (stop-grad), not a learned head — that head is exactly
  what v1 showed doesn't learn.
- **Speed |v_i|:** finite difference of the track, EMA-smoothed (window ~3 steps). During rollout,
  clamp σ_i (EMA + floor) so decode noise can't whipsaw the window.
- **Scales (self-derived, not game constants):** v0 = median nonzero track speed over the training
  set (computed, logged). σ_min = one field cell. σ_max = ~half the field extent. All three logged
  in the report; none hand-tuned per result.
- **No region mask anywhere.** Entity-relative locality replaces board-relative masking — that is
  the descaffolding claim being tested. Gate-1 leakage is therefore MEASURED, not assumed (below).

## STAGE F1 — cheap prechecks (before any training; ~minutes, all eval-only ground truth allowed)
1. **σ distribution sanity:** histogram σ_i per track class on real data — ball-track σ ≈ σ_min,
   static-slot σ ≈ σ_max, paddle bimodal (rest/moving). If ball σ isn't pinned near σ_min, fix v0
   logic before training. Save `results/focus_v2_sigma_hist.png`.
2. **Center sanity:** median px distance from c_ball to the true collision cell center at approach
   ticks (uses true state, eval-only). Expect ≈ GEN1c track error (~1–3.6px). If ≫, the
   field-coords calibration is wrong — stop, fix, rerun precheck.
3. **Window coverage:** fraction of approach-tick true collision cells receiving ≥50% of the ball
   window's mass. This is the structural ghost-gate mechanism; expect ≫ v1's 1× base before any
   training. If it isn't, (d) is dead on arrival — report and stop (cheap kill, the house rule).

## STAGE F2 — train + gates (same protocol as v1 for comparability)
One thing changed vs v2.1: the read. Frozen core, train injection only, decorrelated sparse data,
**same 27,612 held-out cases** as FOCUS_ATTENTION_REPORT.md. Conditions:
| condition | center | σ | purpose |
|---|---|---|---|
| C1 reference | fixed 3×3 @ ball (v2.1) | — | the bar (0.79 / 0.044) — cite, no retrain |
| C2 control | free-learned | sharp fixed | v1 variant 3 — cite (0.73 / 0.230 / 1× base), no rerun |
| C3 ablation | free-learned | speed-σ | does σ alone help? pre-registered expectation: fails like C2 |
| C4 ablation | anchored | fixed 3×3-equiv | isolates the anchor's contribution |
| **C5 = (d)** | **anchored** | **speed-σ** | the candidate |
**Pre-registered bars for C5:** present-bounce ≥ 0.75 · ghost ≤ 0.06 · focus mass on the true
collision cell ≥ 10× base · largest injection effect lands on the motion-matched (ball) track slot
(measured by argmax over slots, not assumed) · gate-1 leakage (irrelevant-inj / relevant-inj) ≤ 0.2
without any region mask. Report (no hard bar): the fast-ball split — speed-σ's predicted upside is
here; v1 capped at 0.71–0.78 vs fixed 0.87.
**Failure triage (pre-committed):** focus mass LOW → center/track precision is the blocker — measure
c-to-cell px, reconnects to the precision thread; STOP and report, do not tune scales. Focus HIGH but
ghost FAILS → injection/gating issue — one bounded pass over the injection gain only. C3 ≥ C5 →
the anchor isn't load-bearing after all — surprising, report as its own finding.

## STAGE F3 — banking
- `FOCUS_V2_REPORT.md` (house style: verdict / mechanism / banked vs not / artifacts). Honest claim
  if it passes: **focus from self-derived physical priors** (position anchor + speed-width), NOT
  "emergent focus" — emergence-from-loss remains open and the report says so. If C5 passes, the
  hand 3×3 AND the brick-region mask are retired from the live path (re-run the v2.1 no-regression
  trio + gate-4 with C5 in place); `STATUS.md` fork → resolved-(d); RESEARCH_LOG one entry + lesson
  ("priors from self-derived physics beat both hand-wiring and pure emergence" — or the honest
  negative). Update `architecture.html` (brickread block verdict/rows, ledger row, next-steps).
- Artifacts: `jepa/g2b_focus_v2.py` · `jepa/focus_v2.pt` · `results/focus_v2_{sigma_hist.png,gates.npz,fastball.npz}`.

## Guardrails (unchanged + new)
- All GEN1c guardrails hold. Pixels-only on every non-eval path; true state only inside gates/prechecks.
- No `BALL_SLOT`/naming constants and no region masks anywhere in the new read path.
- σ scales computed from data once and logged — never tuned against a gate result.
- Bars above are the pre-registration; C2/C3 controls are mandatory in the report table.
- Known limit to note in the report, not to fix here: speed is a proxy for interaction density — a
  fast-but-irrelevant mover (e.g. a scrolling background in a later game) earns an unneeded tight
  read; acceptable v1 default, future refinement = σ from prediction-error density.
