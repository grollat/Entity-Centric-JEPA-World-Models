# Claude Code — Agency on first-order flow: re-pose effector ID as action→(translation, curl)

## Why
The rotation probe PASSED for agency: curl sign-accuracy ~80%, translation confound defeated (rot 0.024
vs trans-only 0.005, ~5×), stationary floor 0.000, and the agency preview **action→curl R²=0.125 vs
action→displacement R²=0.002 (~60×)**. So the 56% effector floor is a *probe blind-spot*: a rotate-in-
place tank is invisible to action→displacement but visible to action→curl. Bank the fix — make agency
read the full first-order flow (translation + rotation), not translation alone.

**Scope caveat carried from the probe (do not over-reach):** only the curl **sign/presence** is reliable
at 5px; magnitude is SNR-weak (r 0.25–0.36 at window-4, ~0 single-frame) and divergence is noise-
comparable. Use curl as an **agency** signal (presence/sign correlated with action). Do **NOT** wire curl
*magnitude* into the predictor as a pose state — that fidelity is deferred (temporal integration vs lag),
the same mechanism-established / fidelity-deferred split as the carried write.

## Scope (the agency stage only)
Add a per-entity curl feature to the identity stage and re-pose the effector detector as
action→(translation, curl). Re-run effector ID and slot↔tank swap on Combat. Do **NOT** build the
localization / segmentation fix here; do **NOT** touch the binder, recipe, or predictor. This run decides
whether the agency upgrade lifts effector ID off 56% and whether the effector tag stabilizes identity.

## Method
1. **Per-entity first-order flow** at each keypoint window — translation $\bar v$ and curl $\omega$, the
   probe's operators reused verbatim, curl at the window the probe found best (~4 frames; note the lag).
2. **Re-pose agency:** effector $=\arg\max_{\text{slot}}$ correlation of the action sequence with the
   joint $(\bar v,\omega)$ response (R² / canonical correlation of action onto translation+curl),
   generalizing the current action→displacement detector. It MUST reduce to the old detector when
   $\omega\!\approx\!0$.
3. **Effector ID on Combat:** report effector-hit % (vs the 56% baseline) and — the number that matters —
   the **two-tank separation**: action→flow R² on the true player vs the enemy, the discriminative gap,
   as a **per-episode distribution, not pooled**.
4. **Identity knock-on:** does a stable curl-based effector tag cut the slot↔tank **swap rate** (53%
   baseline)? The effector is now anchored ("the tank whose rotation tracks my actions"), breaking the
   identical-sprite symmetry for one of the two. Report swap rate effector-anchored vs salience-only.

## No-regression gate (generality — REQUIRED, the whole point of the project)
action→(translation, curl) must be a **strict generalization**. On Pong and Breakout (translation-only
effectors, $\omega\!\approx\!0$) the re-posed detector must STILL hit the effector **100%** — adding the
curl term cannot degrade the games where translation already sufficed. If it does, the joint detector is
mis-weighted (normalize each channel to its own scale); fix the combination, do not special-case a game.

## Decision (pre-registered)
- **PASS:** effector-hit lifts well above 56% AND the two-tank separation gap is clearly positive
  per-episode AND Pong/Breakout stay 100% ⇒ bank the agency upgrade (general result: **agency =
  action→first-order-flow**, MST-grounded). Bonus if the swap rate drops (identity partially cracked).
- **FAIL:** effector ID doesn't lift despite the R² preview ⇒ localize — joint-detector weighting, or
  per-episode variance in action→curl. Do NOT advance to any predictor pose-state until effector ID is
  solid.

## Do NOT
- No orientation / sim state as input — eval-only. Curl from flow only.
- Curl as agency **sign/presence only** — do NOT feed curl magnitude into the predictor as a pose state
  (SNR-limited, deferred).
- No game-specific template or pixel-value masking; the detector is the generic action→first-order-flow
  form, reused by every game verbatim.
- Don't touch localization / binder / recipe — agency stage only.
- Per-episode distributions + the two-tank gap, never a single pooled R².

## Persist
`results/combat_agency_flow.npz`: Combat effector-hit % (vs 56%), per-episode two-tank separation gap,
swap rate (effector-anchored vs salience-only), **Pong/Breakout effector-hit regression**, the joint-
detector channel weights. Update `SEED_ROBUSTNESS_REPORT.md` (agency section) and `LEDGER.md` (the row:
action→displacement → action→first-order-flow, game-general — would Space Invaders reuse it unchanged?).

## Transferable result
Agency upgraded from action→displacement to **action→(translation, curl)** — the general, MST-grounded
form that identifies a rotate-in-place effector and reduces cleanly to translation where rotation is
absent (Pong/Breakout unaffected). It anchors one of two identical agents, partially attacking the
identity blocker as well. Localization and non-effector correspondence remain seed-limited (segmentation-
lite still the open lever); curl **magnitude** as a predictive pose state stays deferred (SNR/lag),
revisited only if the aiming/precision arc needs barrel orientation.
