# Claude Code — GEN2 coupling: diagnose before you fix (routing vs enactment)

## Why this exists
Stage 0 passed (residual carries occupancy 0.998 linear, grid-free, non-grid 0.90). But the Stage-2
coupling on the **raw 32-channel dense read** stalls: present-bounce **0.59** (v2.1 hand-grid bar ~0.79),
**paddle mis-routed**, **mutable ~0**. That's three failures bundled, and the candidate fixes target
DIFFERENT ones. Two fix-iterations already spent — **do NOT tune again blind.** This is a pure
diagnostic pass: cheap probes that say which failure we're fighting, so the fix is chosen, not guessed.

Framing to hold: the bounce is **0.998 decodable but 0.59 enacted** — the project's decode-vs-use gap
("readable, not simulated") at the coupling. The probe below splits the use-gap into its two causes.

## DISCIPLINE
- Diagnostic only. No new training of the real coupling beyond the tiny controls below. Frozen
  binder/predictor/encoder; the residual field is the Stage-1 module as built.
- True state only inside eval/gate (yardstick), never on the model path. Pixels-only stays the rule.
- Each probe has a pre-registered read that maps to a fix. Report the numbers; let them decide.

## PROBE A — oracle routing (separates ROUTING from ENACTMENT) — the decisive one
Temporarily HARD-route the field injection to the ball slot (bypass the learned routing entirely),
everything else identical, and re-measure on the SAME held-out cases as v2.1:
- present-bounce, ghost, mutable-update localization.
**Pre-registered read:**
- present-bounce jumps toward the v2.1 bar (≥ ~0.75) under hard-routing ⇒ **ROUTING-BOUND.** The dense
  read is fine once it reaches the right slot; the learned routing is the failure. → fix = **Option 2
  (speed-σ anchored read)**, which is now genuinely motivated: the dense read is the first regime with
  real signal-to-noise pressure (cf. the focus-is-an-SNR-rung theory — focus had nothing to do on the
  clean hand-grid; it does here).
- present-bounce stays ~0.59 even with perfect routing ⇒ **ENACTMENT-BOUND.** The coupling can't turn
  the noisy 32-ch local signal into the bounce regardless of slot. → fix = **learned low-dim bottleneck**
  (Probe B decides its width), NOT the hand presence/absence scalar.
- intermediate (rises but short) ⇒ BOTH; fix routing first (it's cheaper and may lift enactment), re-probe.

## PROBE B — read-dimensionality sweep (sizes the ENACTMENT fix, only if A says enactment-bound)
Train ONLY a small learned projection `residual(32ch) → k` feeding the existing coupling, sweep
k ∈ {1, 2, 4, 8, 32(=raw)}, same data/cases. (k=raw is the current 0.59 baseline.)
**Pre-registered read:**
- present-bounce recovers at some small k (e.g. k≤4) ⇒ the dense read was just too high-dim/noisy for
  the coupling; a **learned bottleneck** fixes enactment **without** assuming presence/absence — this is
  the principled middle, keeps generalization. Pick the smallest k that clears the bar.
- even k=1 learned ≈ 0.59 but a HAND occupancy scalar (presence/absence) clears it ⇒ the gap isn't
  dimensionality, it's that the learned summary can't find "occupied" from the residual unsupervised.
  Only THEN is the hand presence/absence scalar justified — as a **noted scaffold** (it re-introduces a
  field-state assumption of the kind rung 2 removes; last resort, label it honestly).
Report k-vs-present-bounce as the curve, and whether a learned k=1 matches the hand scalar (the clean
test of "is the binary-presence assumption doing real work or is it just a bottleneck").

## PROBE C — mutable-update target density (the THIRD failure, independent of A/B)
`mutable ~0` is entity→environment (ball erases brick) and neither A nor B touches it. Check it's the
G2b second-order trap, not an architecture wall:
- measure the fraction of cells that CHANGE per step (expect ~0.1–1%); confirm the update head is
  supervised on the **dense next-state occupancy**, not the **sparse change** (a head trained on "what
  flipped" sees ~0% positives → learns nothing).
- quick control: retarget the update head to dense next-state, re-measure mutable localization R².
**Read:** dense-target recovers R² ⇒ it was the target-density trap (a supervision fix, cheap, not
architectural). Still ~0 ⇒ a real coupling-can't-write problem, escalate separately.

## What to report back (the checkpoint)
A one-screen table: Probe A (present-bounce: learned-route vs hard-route), Probe B curve (if run),
Probe C (sparse-target vs dense-target R²). Plus the verdict: ROUTING-BOUND / ENACTMENT-BOUND / BOTH,
and therefore which fix is green-lit — **do not implement the fix in this pass**, just name it from the
pre-registered map above. Hold for confirmation before building.

## Cost
Probe A = no training (hard-route is a wiring change + re-eval). Probe B = one tiny projection per k
(minutes each). Probe C = one re-target + re-eval. All on the existing frozen stack and held-out cases.
Total ≈ an afternoon, and it converts "guess between two architectural options" into a chosen fix.

## Pre-registered fix map (so the next handoff is mechanical)
| diagnosis | fix | generalization cost |
|---|---|---|
| routing-bound | Option 2: speed-σ anchored read (`claude_code_focus_v2_speed_sigma.md`) on the dense residual | none — dense read stays pure; first real SNR test of focus |
| enactment-bound, small-k recovers | learned k-dim bottleneck on the residual | none — discovered low-rank summary, no presence assumption |
| enactment-bound, only hand scalar works | hand presence/absence occupancy readout | NOTED scaffold — re-introduces a field-state assumption; last resort |
| mutable~0 from sparse target | supervise dense next-state (G2b lesson) | none — supervision fix |

## Artifacts
`jepa/gen2_coupling_diagnose.py` · `results/gen2_probeA_routing.npz` ·
`results/gen2_probeB_dimsweep.npz` (if run) · `results/gen2_probeC_targetdensity.npz`. No report/banking
this pass — it feeds the fix decision.
