# Claude Code — Pac-Man, sequential: ATTENTION payload → then PERCEPTION (proposer)

**Role split:** this is the spec; you implement. This continues `claude_code_phase5_pacman.md` after **P5.0 = FA.3
is DONE** (Pac-Man rejoined the unified `full_architecture/` path; WM BFO PASS: continuant R²=0.99 held-out,
junction rollout 8.1 vs CV 12.9). Do **not** re-port Pac-Man and do **not** fork — extend the one code path.

Two phases, run **in order**. Phase B is **gated** on Phase A's *representation-adequacy* verdict (A0), so we never
build perception on a representation we're about to change.

---

## Standing rules (unchanged, load-bearing here)
- **Oracle = data-generation only** (`oracle-is-datagen-only`): `g.info()` may pick the demonstration teacher's
  actions + label rewards *during data collection*; the DEPLOYED agent reads only perception (Phase B), and the
  eval-only `win()` scorer is the sole exception. Phase A is a *planner* question → the oracle seed is a legitimate
  scaffold there.
- **One code path, all 5 games.** After any architecture change, re-run `full_architecture/nonreg.py` on all five
  and snapshot the per-game scorecard + a GIF to `phase5/results/nonreg_snapshot/<date>/`. A regression on the
  prior four is a hard fail.
- **Grep-clean.** No maze-graph, no ghost-mode logic, no game name on the model path except `config.py`; no
  `g.info()` on the deployed path.
- **No hand constants.** Horizons, thresholds, channel count are measured/derived and asserted in the report.
- **Test at real game stages.** Every claim is evaluated early (dense pellets, all ghosts housed) AND late (few
  pellets, ghosts loose) AND during frightened mode (post power-pellet) — not one convenient regime.
- **Docs↔code sync.** Any code/result change updates `paper/full_architecture_reference.tex` (the living reference),
  the paper, and memory, and recompiles.

---

## PHASE A — the attention payload (oracle seed). *This is why Pac-Man is in the plan.*

### A0 — Representation-adequacy gate (NEW; the thin-slot flag). Cheapest; run first.
FA.3 passed BFO but with **slot-std 0.11** — low. Position decodes (R²=0.99), so it is not the pathological washout,
but P5.2 needs *per-entity* signal (which ghost to attend to), not just aggregate position. Establish whether the
four ghost slots are individually separable before spending effort on the attention test.

Measure, on held-out episodes, from the bound latents:
- **(i) Per-ghost identity decode:** can a linear readout recover *which* ghost (0..3) a slot is, above chance?
- **(ii) Per-slot residual variance:** the slot latent's variance *after* projecting out the shared
  position/field code — is there per-entity structure left, or is the slot ≈ position + a common field vector?
- **(iii) Pairwise slot separability:** are two simultaneously-present ghost slots distinguishable (not collapsed
  onto the same latent)?

*Verdict:* **GREEN** = the slots carry recoverable per-entity signal (even if compact) → proceed to A1/A2 and B.
**RED** = the slots are position-only / field-dominated (identity ≈ chance, residual variance ≈ 0) → **STOP the
sequence.** The finding is that the FA.3 representation is too thin for competition-attention; the next prompt is an
*architecture* fix (e.g. reduce the occupancy field's dominance on the slot injection, or add a per-slot
appearance/identity channel from M1 chroma + `e`), NOT the proposer. Report either way with the numbers.

> Optional attribution note for the paper (not a gate): re-run the FA.3 collapse fix with the OLD Pac-Man sprite (or
> grayscale-only) through the unified path, to report how much of the R²≈0→0.99 recovery is the round `_disc` sprite
> vs. the architecture. One line in the scorecard.

### A1 — Multi-channel value generality (P5.1). Reuse `phase4/si_multichannel.py` + `nonreg_allgames.train_value`.
Same `N`-channel value + reward decomposition, no Pac-Man-specific code. Reward sources: pellet +10, power-pellet
+50, ghost-eaten +200, caught −. *PASS iff* more channels populate by reward magnitude AND credit/play improves,
showing the decomposition is general — **not** SI-fitted.
> Do NOT claim "emergent disentanglement": the router is reward-*value* clustering and Pac-Man's rewards are also
> sparse disjoint events. More channels populating = multimodal-magnitude clustering (useful for credit), not
> disentanglement. State this.

### A2 — Value-based attention selection under competition (P5.2). The decisive science.
Reuse the attention cluster verbatim: `phase4/si_counterfactual.py` (sal(e)=R(act)−R(ignore) under the WM rollout),
`phase4/si_priority.py` (priority = surprise × objective), `phase4/si_recruit.py`. On the oracle seed. Evaluate at
the three game stages above.
*Report each (a number, not a verdict word):*
- **(a) Selection among 4 ghosts** — the counterfactual objective ranks the actually-lethal ghost above the
  SI thin-competition ceiling. Maze/graph handled by the WM rollout (no maze-graph code).
- **(b) Combining HELPS** — priority = surprise × objective beats *either signal alone*. This is the SI-neutral
  test (74/76/75) that four differential ghosts should finally separate. **If it comes back neutral, that is a
  real result — report it honestly, do not tune it to pass.**
- **(c) Recruitment as a persistent slot** — a ghost leaving the house / rounding a corner toward Pac-Man becomes
  a *tracked* slot (instantiate → presence on → persists), the real test SI could only proxy.
- **(d) Role-reversal clincher** — after a power-pellet, the counterfactual objective flips a ghost threat→target
  automatically (rolled-forward consequence = +200, not −life), with **no mode logic on the model path**.
- **(e) Distractor / return-to-goal** — a transient surprise (far ghost, fruit) captures briefly, then attention
  returns to the goal-relevant slot.

**Phase A verdict:** A0 (representation) + A1 (value general) are the gate to Phase B. A2 is the payload — report it
fully; a neutral/negative A2 is a scientific finding, and it blocks B only if it fails *because* A0 was actually RED
(thin slots), in which case you should already have stopped at A0.

---

## GATE A→B
Proceed to Phase B **iff A0 is GREEN and A1 passes** (the representation carries per-entity signal and the value is
general). Otherwise stop and report — the next step is an architecture fix, not perception.

---

## PHASE B — perception-only Pac-Man (the proposer). Completes the 5/5 no-oracle ladder.

### B1 — Train the Pac-Man proposer + perceived-seed probe.
Train a Pac-Man proposer the same way as the others (self-supervised on renders: K=8 keypoints, transport-recon +
coverage; `phase0/proposer.py` + `phase0/train_proposer.py`; per-game checkpoint per the audit —
`full_architecture/perception.py::_PROP["pacman"]`). Then run the detection-quality probe
(`full_architecture/perceived_seed_probe.py`) vs the eval-only groundtruth.
*Report honestly:* Pac-Man is the hardest perception case (dense maze + pellets + 4 near-identical small ghosts).
Report **recall on the GHOSTS specifically** (the entities that must become slots), not just aggregate — and the
median match error. Low ghost recall = the perceived seed can't drive per-ghost binding, which caps Phase B (say so;
don't paper over it).

### B2 — Wire the FA.2.5 perceived controller for Pac-Man.
Extend `full_architecture/perceived_state.py` + `perceived_controller.py` to Pac-Man: perceived detections → agency
effector (Pac-Man) → mover salience (ghosts) → finite-diff velocity → value/AWR → deployed action. Demonstration
teacher for data-gen (the Pac-Man heuristic, may read g.info — data source only); deployed play reads only the
perceived state; `g.info()` only in the eval-only `win()` scorer (clear the pellets).
*PASS iff* the perceived controller beats its random floor perception-only, grep-clean. Report the honest gap to the
oracle-seed controller and to a scripted reference — this is the cost of perception, and it completes the
perception-only ladder (be explicit that Combat remains at chance, so "5/5 perception-only" is qualified).

---

## Persist
Update `phase5/PHASE5_REPORT.md` (A0 numbers + the go/no-go, A1/A2 attention results with the honest combining-helps
number, B1 ghost-recall, B2 perceived WIN% vs random). Re-run the all-5 non-reg + snapshot. Sync
`paper/full_architecture_reference.tex` (a Pac-Man attention subsection + the perceived row), the paper, and memory.
**Headline if A2 lands:** the same reward-grounded, model-based planner that plays SI plays Pac-Man — selecting
among competing ghosts, recruiting them as slots, and flipping threat↔prey on a power-pellet — with no maze-graph and
no ghost-mode logic. **Headline if A0 is RED:** FA.3's compact slots don't support competition-attention → the
occupancy field is over-carrying, and the fix is a richer per-slot channel — a cleaner finding than a forced pass.
