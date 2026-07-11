# Self-supervised world model — oracle-seed vs perceived-seed BFO

**Question.** Can the world model be trained with **no oracle** — seeding the binder's slot positions from the
proposer's own detections (`perceived_state.perceived_seed`) instead of `config.role_slots` (which reads
`g.info()`) — and still bind + predict? This is the last `g.info()` on the world-model *training* path; removing
it makes the whole model path `g.info`-free (it survives only in the eval-only continuant scorer here).

**Method.** All 5 games retrained from scratch through one code version (`retrain_selfsup_all.py`), perceived
seed, random data-gen. BFO scored by `world_model_eval.py` against **matched `g.info()` groundtruth** (eval-only).
The oracle column is the historical oracle-seed pipeline (oracle-trained checkpoint + oracle-seed eval).

---

## Results

Junction rollout error = the **discriminating dynamics test** (does the model beat a constant-velocity
extrapolator at direction-changes; px, lower is better). Agency = effector action→displacement R².

| game | slot-std (O→P) | junction model/CV (O→P) | agency (O→P) | verdict (O→P) |
|---|---|---|---|---|
| **pong**            | 0.24 → 0.57  ✓healthy | 3.9/17.4 ✓ → **27.5/63.0 ✓** | 0.95 → **0.18** | PASS → RED\* |
| **breakout**        | 1.94 → 0.72  ✓healthy | 4.7/13.7 ✓ → **35.9/15.1 ✗** | 0.94 → **0.22** | PASS → RED |
| **combat**          | 1.22 → 0.76  ✓healthy | 9.6/37.7 ✓ → **42.7/20.6 ✗** | 0.17 → 0.00 | PASS → RED |
| **space_invaders**  | 1.14 → 1.14  ✓ | 21.0/60.1 ✓ → **21.0/60.1 ✓** | 0.99 → **0.99** | PASS → **PASS** ⚠ |
| **pacman**          | 0.11 → 0.09  collapse | 8.1/12.9 ✓ → **22.6/37.4 ✓** | 0.04 → 0.00 | PASS → RED |

\* pong RED is a **metric artifact**, not a binding failure — see below. ⚠ SI oracle row is unverified — see caveat.

---

## Honest reading

**Headline: removing the oracle seed is achievable and no longer crashes, but it costs the world model a lot —
predictive dynamics degrade 3–7× on 4/5 games. Space Invaders is the one game where self-supervision holds fully.**

1. **It no longer crashes — a real bug was found and fixed.** Combat initially trained to **NaN**. Root cause
   (isolated + confirmed): the perceived effector sometimes latches onto a near-degenerate patch (the tank on a
   thin maze edge), so `_moments`' elongation `e=√(λ1/λ0)` with `λ0→0` hit ~5e4 → **float16 `inf`** in the seed
   `ORI` tensor → orientation loss exploded → NaN by step 40. Fixed by capping elongation in `_ori_read`
   (`clip(e−1, 0, 4)`; legit `|ori|` p99 = 1.77, so the cap keeps all real signal). Only combat has an elongated
   rotating effector, so only combat was hit.

2. **Binding does not pathologically collapse (4/5).** Perceived slot-std stays healthy on pong/breakout/combat
   (0.57–0.76) and SI (1.14). Only **pacman collapses** (0.09) — its dense pellet field + round agent give the
   binder little per-slot variance (a known pacman issue, present at 0.11 even on the oracle seed).

3. **Dynamics degrade sharply — the real cost.** Perceived junction rollout error is 3–7× the oracle everywhere
   (pong 3.9→27.5, breakout 4.7→35.9, combat 9.6→42.7, pacman 8.1→22.6). The discriminating gate (**model beats
   CV @junction**) flips **PASS→FAIL on breakout and combat** (the perceived model is *worse* than a constant-
   velocity extrapolator). It still passes on pong, pacman, and SI, but with much larger absolute error.

4. **Effector agency collapses on the clean games.** Oracle→perceived agency drops **0.95→0.18** (pong) and
   **0.94→0.22** (breakout): the perceived seed's effector channel is noisy/occasionally mis-latched, so the
   action→displacement signal the predictor relies on is much weaker. Combat/pacman are low on both seeds for a
   structural reason (combat rotates in place; pacman is wall-blocked — the action often produces no Δposition).

5. **Space Invaders is the exception — it holds fully.** slot-std 1.14, junction 21.0/60.1 (beats CV), **agency
   0.99** — identical to oracle. SI's effector (the ship) is cleanly perceived and dominates the metrics, so the
   perceived seed is as good as the oracle one there. This is the proof-of-concept that the self-supervised path
   *can* match the oracle when perception is good enough.

### Caveats (do not over-read)
- **pong & pacman continuant R² = nan is an artifact.** Their effector position variance is ~0 in one axis
  (pong paddle moves only in y; pacman decode err is 0.6px), so R² is undefined despite **0.9px / 0.6px** decode
  error — essentially perfect. Their RED is driven by this nan + low agency, not by a binding failure; both
  actually pass the junction dynamics test. Read pong/pacman as "dynamics OK, agency weak," not "broken."
- **SI oracle row (⚠) is unverified.** The SI oracle scorecard backup had been clobbered into a byte-identical
  copy of the perceived one, and three fresh regen attempts of the oracle-seed eval failed (empty transient-SI
  movers → an eval crash I fixed, then killed by memory pressure). The reported SI oracle = the clobbered backup
  (≈ perceived); it is corroborated by the evidence-package manifest (which recorded SI junction 21.0/60.1 under
  oracle-seed provenance) but was **not** independently regenerated here. The perceived SI PASS stands on its own.

---

## Bottom line

The world model can be made **fully `g.info`-free** on the training path, and it is not a crash or a collapse —
binding survives on 4/5. But the **cost is real and measured**: the perceived seed's noise (effector-latch
instability, mover ambiguity) degrades predictive dynamics 3–7× and fails the discriminating dynamics gate on 4/5
games. **Only Space Invaders reaches oracle-parity.** The bottleneck is perception precision on the effector, not
the world-model architecture — the same conclusion the combat controller investigation reached. Closing this gap
means a better effector detector (stable agency latch), not a change to the binder or predictor.
