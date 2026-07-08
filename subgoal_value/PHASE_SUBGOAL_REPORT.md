# Sub-goal value (artificial basal ganglia) — Phase A report (Combat, oracle state)

Tests whether decomposing the multi-channel value into **discovered sub-goals** adds a capability the flat value
lacks, and whether the plan is legible. All in `subgoal_value/` (no shared-code change yet). No hand constants:
k swept by silhouette, σ = measured median pairwise distance, sub-goal horizons = measured channel horizons.

## A1 — sub-goals are DISCOVERED and interpretable (gate PASS, with a caveat)
Clustering the oracle-state vectors in the H frames before each ±reward (progress / threat) yields prototypes that
decode sensibly: **progress = "aimed at the opponent" across a range continuum** (|bearing| 0–14°; dist 0.13 "in
range + fire" → 0.46 "aim + far"); **threat = close-range danger** (some with the opponent oriented at me, bearing
39–51°). CAVEAT: silhouette peaks at only **0.28** — Combat's pre-reward states are a CONTINUUM (aim while closing),
not sharply separated chunks. So the "sub-goals" are soft/overlapping, not discrete behavioural modes.

## A3 — the decomposition ablation (oracle Combat, 3 seeds × n=60)
| rung | seed0 | seed1 | seed2 | mean | value std (flat→rung) |
|---|---|---|---|---|---|
| 1. flat multi-channel | 58 | 53 | 37 | **49%** | 0.015 (collapsed) |
| 2. + sub-goal shaping | 65 | 47 | 63 | **58%** | **0.057** (un-collapsed, every seed) |
| 3. + predictive credit | 72 | 52 | 60 | **61%** | 0.024–0.065 |
| 4. + WTA-selector policy | 52 | 43 | 33 | **43%** | — |

- **ROBUST: sub-goal potential shaping un-collapses the value** (std 0.015→0.057, ~3–5× every seed). The dense
  potential-based-shaping credit (policy-invariant: `γΦ(s')−Φ(s)`) is exactly what the collapse diagnostic said was
  missing — it gives the value a per-frame signal on a game whose native reward is one terminal ±1.
- **MODEST + NOISY: win% lift** flat 49% → predictive 61% (+12pp, ~2 SE, 2/3 seeds — seed 1 did not show it). Model-
  based predictive credit (forward-model K-step "heading-toward-sub-goal") is the biggest step, as hypothesised.
- **HONEST NEGATIVE: the WTA-conditioned policy HURTS** (43% < flat 49%) — the argmax-value selector is a good
  read-out but a poor policy input as wired. Best config = rung 3 (predictive, no WTA policy).

## A4 — plan visualization (`combat_plan.gif`, `combat_plan_timeline.png`)
- Timeline: the **flat value ≈0 until the terminal hit**, while the **sub-goal potentials carry dense signal
  throughout** — the credit-signal contrast that explains the un-collapse. ✓
- Overlay GIF: shows the WTA-active sub-goal + potentials + action. BUT the potentials are **diffuse and co-active**
  (all ~0.1–0.3, none near 1), NOT a crisp one-at-a-time approach→aim→fire sequence — because A1's clusters are a
  continuum. So the plan is legible as *dense credit*, but NOT as a discrete behavioural chunk sequence in Combat.

## Phase-A verdict (honest, per the spec's capacity-vs-precision framing)
The decomposition **adds a measured capability** (robust value un-collapse + a modest ~+12pp oracle-Combat lift) —
so **capacity IS a real lever**, confirming the hypothesis in part. BUT: (1) the lift is modest/noisy, not a solve;
(2) the plan is not crisply sequential in Combat (continuous sub-structure); (3) the **precision wall is larger** —
the E2 control (flat value on the PERCEIVED state + true heading) reached only **18%** vs the oracle flat's ~49%, a
~31pp perception gap that dwarfs the +12pp capacity gap. So for the DEPLOYED (perceived) Combat controller,
precision is the bigger wall; the decomposition helps the value but does not overcome perception. Both are real.

## Phase B — generality + the NO-REGRESSION HARD GATE (oracle, n=60): FAILED (not inert)
| game | flat | +shaping | +predictive | +WTA |
|---|---|---|---|---|
| space_invaders | 47% | 53% | **83%** | 73% | ✅ helps (SI's value is collapse-prone too) |
| breakout | 100% | 100% | 100% | 100% | ✅ inert |
| **pong** | **100%** | 73% | **0%** | 0% | ❌ **REGRESSES** |
| combat | 49% | 58% | 61% | 43% | (Phase A) |

**The decomposition HELPS the collapse-prone games (Combat 49→61, SI 47→83) but BREAKS pong (100→0% with predictive
credit).** Per the hard gate ("a gain on Combat bought with any regression does not count; fix so sub-goals are inert
where the flat dense-reward value already suffices"), **the current nesting FAILS — it is NOT inert.** Even
potential-based shaping (policy-invariant in theory) dents pong (100→73) under finite-data AWR, and the model-based
predictive credit (NOT potential-based) crashes it to 0% — a poor forward model on pong's fast ball feeds garbage
sub-goal advantage, and the policy learns to concede. Pac-Man (the spec's clearest discrete-sub-goal test) is NOT in
the `nonreg_allgames` oracle harness (its controller is in phase5) → not run.

## OVERALL HONEST VERDICT
The artificial-BG decomposition is a **promising but not-yet-shippable** mechanism: it robustly un-collapses the
value and helps the collapse-prone games (Combat modestly, SI strongly), but it **fails the no-regression gate** by
denting pong where the flat value already suffices. The required fix — make the sub-goal credit **inert when the flat
value is already discriminative** (e.g. gate the sub-goal contribution by the measured flat-value collapse, and/or
drop the non-policy-invariant predictive credit on games whose value is not collapsed) — is the real next step; it is
NOT done here. Nothing was shipped to shared code (all in `subgoal_value/`), so the 5-game baseline is intact. Honest
outcome: capacity is a real lever for the collapse-prone games, but the decomposition as built is not general.
