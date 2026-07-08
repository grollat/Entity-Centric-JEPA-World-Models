# Combat perceived-controller — DIAGNOSE-then-FIX investigation (2026-07-03)

Combat perceived ≈ chance while oracle-state = 58%. Measured each link (D0–D3), scored ONLY against eval-only
groundtruth (`config.role_slots`), non-invasively (separate scripts, no shared-code edit). **The hypothesis that the
opponent is missing from the state was REFUTED; so were "presence inversion" and "weak teacher". The confirmed fault
is static-maze JUNK in the mover slots that cannot be removed by a general, inert selection rule.**

## D1 — is the right thing in the state? (`diag_perception.py`, 8 eps, vs groundtruth)
- effector-channel correct (agency within 6px of the true green tank): **82%**
- **OPPONENT in a selected mover slot: 100%** ← refutes "opponent not in the state"
- recall in any detection: effector 100% · opponent 100% · shells 116%
- opponent nearest-detection error: **median 3.1px** (87% within 4px, 21% within 2px) — present AND fairly precise
- **but 45–53% of the KG selected "movers" are STATIC junk** (maze corners near no true entity)

## D2 — localize the fault
- **D2a presence/motion/chroma:** presence is **NOT inverted** — true movers mean **0.89** vs static **0.41** (my
  earlier "inverted" note came from one cherry-picked frame; refuted). Magno separates on AVERAGE (movers 0.120 vs
  static 0.001) and chroma too (0.154 vs 0.045), BUT per-detection both are too noisy to gate on (see D4), and the
  combat maze walls are themselves coloured, so chroma can't separate tank-from-wall in practice.
- **D2b agency:** R²(action→Δposition) **0.61** vs R²(action→Δheading) **1.00** — heading-dominant, but the
  Δposition rule still finds the effector 82% of the time (adequate; a minor lever, not the wall).
- **D2c heading:** `_heading` fires on **92%** of frames but with **31° mean angular error** — present but too noisy
  for aiming (fire cone ~9°). (An earlier oracle-heading diagnostic — perceived state + TRUE θ — reached only 18%,
  so heading is a contributor, NOT the whole gap.)

## D3 — teacher competence (`diag_agency_teacher.py`, 50 eps)
- current `combat_heur`: **66% win**, action mix 97% FIRE / **0% drive** (never approaches)
- approach-augmented (drive UP when far & aimed): **60% win**, 87% drive — **approach wins LESS**, so it is NOT the
  missing ingredient. AWR has a competent teacher already; the teacher is not the wall.

## D4 — candidate fix tested OFFLINE first (cheapest-first) → REFUTED, nothing shipped (`d4_prototype.py`)
Clean the junk by keeping only movers co-located with MAGNO motion (D2a's separator). Requirement: clean Combat AND
be inert on pong/SI. Result:

| gate | Combat opponent-kept | Combat junk | pong changed | SI changed |
|---|---|---|---|---|
| current (baseline) | 100% | 53% | — | — |
| magno > frame-mean | **13%** (drops opponent!) | 1% | **98%** | **100%** |
| data-driven gap split | 92% | 50% (barely cleans) | 36% | 69% |

⇒ **no general, inert selection-layer fix exists**: any per-detection motion/chroma gate also removes real movers
elsewhere (a slow ball, a still-aiming tank) → not inert (would regress pong/SI, repeating the earlier mistake), and
the aggressive version drops the small opponent tank itself. So **D4 ships nothing** — the cheap offline prototype
caught the failure before any shared-code change or non-reg run.

## D0 — the oracle ceiling (`diag_oracle.py`)
Oracle-state controller on Combat: **62%** with the current teacher, **50%** with the approach teacher (approach is
WORSE — corroborates D3). So the target is ~62% and perception→state is confirmed as the gap (perceived ≈ chance).

## D-planner — the DECISIVE measurement (grollat: "the player does NOTHING; precision would move it wrongly")
A precision/detection fault would make the tank move in the *wrong* direction; standing still means the POLICY is
passive. Measured (`diag_planner.py`):
- **perceived value COLLAPSED: std(V) ≈ [0.015, 0.004, 0.012, 0.014]** (essentially flat across all channels).
- perceived deployed policy is **near-uniform**: NOOP 17 / FIRE 27 / DOWN 10 / UP 12 / LEFT 18 / RIGHT 15 — mostly
  spins & fires in place (= "does nothing").
- the ORACLE-state policy on the SAME reward is specialized (FIRE 50 / DOWN 21 / …) and plays at 62%.

**⇒ the chain is: perceived value collapses → no advantage signal → near-uniform / passive policy → the tank spins
and fires in place → inaction.** The proximate wall is the PLANNER/value, not mover-selection. grollat's inaction
observation was the correct tell; my "45% junk / perception wall" conclusion above was PREMATURE (the opponent is in
the state 100%, so per the spec's own branch the wall is the planner — I should have pivoted there).

## Value-collapse cause — data quantity RULED OUT (`diag_value_collapse.py`)
| eps | labels (win+loss) | value std(V) | perceived WIN% |
|---|---|---|---|
| 48 | 42 (33+9) | 0.010 | 25% (=random) |
| 200 | 174 (120+54) | 0.007 | 17% |
More demonstration data does NOT un-collapse the value (std stays ≈0.01, win stays chance). ⇒ **NOT a label-quantity
problem.** The perceived state simply cannot discriminate combat's win/loss outcome, so the multi-channel value
regresses to the base rate (mostly-wins → predicts ≈constant P(win) → std≈0.01). The ORACLE state discriminates the
same outcome from the same labels (62%).

## FINAL conclusion (measured, honest)
Combat perceived fails at the **VALUE-LEARNING link**: the multi-channel value **collapses** on the perceived state
(std≈0.01, invariant to data) → no advantage → near-uniform/passive policy → the tank spins & fires in place →
**inaction** (grollat's observation, confirmed). It is NOT: opponent-missing (in 100%, 3px), presence-inversion
(movers 0.89 > static 0.41), teacher quality (approach is worse), or mover-selection (the magno/chroma gate was
refuted offline — drops the opponent + non-inert). The ROOT is that combat's outcome is a **sparse terminal ±1**
that hinges on precise relative aim/geometry in a **stochastic duel** (even the ORACLE ceiling is only 62%), and the
perceived state (coarse positions, 31° heading, junk slots) doesn't carry that signal — so the value has nothing to
fit and collapses. This is a genuine, documented wall, not a bug with a quick fix.

**Fix directions (all non-trivial; none is a free win):** a denser/measured within-episode credit signal so the value
isn't fitting one terminal label (combat's reward is genuinely terminal, so this is shaping — must be MEASURED, not
hand-tuned); OR a sharper perceived aim feature (but perceived+oracle-θ still only reached 18%); OR accept combat
perceived as the honest ceiling. Any attempt must pass the all-5 non-reg. **Nothing shipped this investigation** —
every step was non-invasive, so the recorded baseline is intact: pong 100/21 · breakout 100/100 · combat 62/chance ·
SI 75/62 · pacman BFO PASS.
