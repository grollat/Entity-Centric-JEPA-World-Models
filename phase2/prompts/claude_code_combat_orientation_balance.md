# Claude Code — Combat build-7: balance turn-onset anticipation with smooth extrapolation

## Why
build-6b solved rotation-blindness at the event that matters: the model anticipates action-driven turns
at the **onset** (Δo-direction agreement +0.16 vs CV −0.10 — CV structurally cannot anticipate an onset),
via proto-object read → orientation normalization (unit direction $[\cos2\theta,\sin2\theta]\cdot$NORM\_A,
magnitude-noise removed) → onset-weighted loss $w=1+\beta\lVert\mathrm{accel}(\Delta o)\rVert$ → turn-rich
data. But $\beta\!=\!50$ over-weights onsets and loses smooth-frame extrapolation (aggregate −0.01 vs CV
+0.39). Goal: **beat CV at the onset AND stay competitive aggregate.** The tension is loss-weighting, not
architecture — the action is a predictor input, so "extrapolate unless there's a rotate-action" is a
learnable conditional; a moderate weight should do both.

## Route 1 (first, cheap) — sweep the weighting
- Sweep $\beta\in\{5,10,20,30\}$ plus $\beta\!=\!0$ (control). **Per $\beta$ report BOTH** Δo-direction
  agreement vs CV at **(a) turn-onset** and **(b) all-moving**. Success = onset stays $>$ CV while
  aggregate recovers toward CV. Pick that $\beta$.
- **Also try the action-onset weight** (likely better): replace the noisy second-difference
  $\lVert\mathrm{accel}(\Delta o)\rVert$ with the **noise-free action indicator**,
  $w=1+\beta\cdot\mathbb{1}[\text{rotate-action}]$. The pixel-$\Delta o$ acceleration is a 2nd difference
  of a still-slightly-noisy read → it amplifies read-noise and spends weight on noisy frames (part of the
  aggregate hit); the action *is* the onset, with no read-noise, and directly implements "make the action
  necessary." Compare the two weightings on the both-metric criterion.

## Route 2 (only if no weighting/β balances both) — dedicated Δθ head
A small head predicting Δθ from $[\,\vo \,\Vert\, a\,]$, added to the predictor's orientation output, so the
relational predictor handles smooth extrapolation (unweighted) and the head handles the action-driven
onset (action-weighted). Structurally decouples the two → guarantees both. Gate: onset $>$ CV AND
aggregate $\ge$ CV.

## Do NOT
- Weights from the PIXEL ori / the ACTION only — never the oracle θ.
- Keep the orientation normalization (unit direction + aniso-floor) — magnitude-noise removal is banked as
  necessary.
- Report BOTH onset and aggregate vs CV every run; onset-only or aggregate-only misleads.
- No-regression: Breakout/Pong (ori$=\varnothing$) unaffected by anything here.
- Architecture FROZEN except the (re)trained predictor / the optional Δθ head; phase-1 regression intact.

## Persist
`results/combat_ori_balance.npz`: per-$\beta$ × per-weighting (accel vs action-onset) onset & aggregate
Δo-direction vs CV; chosen config; (if run) the Δθ-head result. Update `SEED_ROBUSTNESS_REPORT.md`,
`LEDGER.md`, `PHASE3_COMBAT_PLAN.md`, memory.

## Transferable result
An orientation predictor that **both** extrapolates smooth turning **and** anticipates action-driven
onsets (beats CV at the onset, competitive aggregate) — via a necessity-balanced loss (ideally weighted by
the action, the noise-free onset signal), or a decoupled Δθ head if a single loss can't. Rotation-blindness
is already solved; this is the fidelity-balance step, and it makes the Combat orientation result clean for
the paper's turn-onset-vs-CV framing (Appendix B).
