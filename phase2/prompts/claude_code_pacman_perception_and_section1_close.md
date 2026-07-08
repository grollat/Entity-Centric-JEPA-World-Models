# Claude Code — Pac-Man perception-only + close Section 1

**Role split:** this is the spec; you implement the build, the non-reg, and the reproducible release, and you output
the final consolidated numbers. The paper Section-1 write-up and the `full_architecture_reference.tex` sync are the
reviewer's part (done from your numbers). Goal: bring Pac-Man into the unified architecture **perception-only** (like
the other four games), get it PLAYING above random, then close Section 1 (all-5 non-reg + snapshot, reproducible
release, final numbers).

**Scope of "working":** basic competent play — clears pellets, avoids ghosts, uses power-pellets — above the random
floor, perception-only. The sophisticated multi-ghost attention / arbitration planner is **explicitly deferred** (the
"competent planner later"); the thin per-entity slots (slot-std 0.11) are fine for basic play (approach pellets via
the field, avoid the nearest ghost via a mover slot). Do not build the attention thesis here.

## Governing rules
- **Perception-only invariant.** Deployed Pac-Man reads only perception (proposer detections → state → value/AWR →
  action); `g.info()` appears ONLY in the eval-only `win()` scorer and as the data-gen teacher during collection
  ([[oracle-is-datagen-only]]). Grep the deployed play loop for `g.info` feeding an action = a violation.
- **One code path.** Extend `full_architecture/` (`perception.py`, `perceived_state.py`, `perceived_controller.py`)
  to Pac-Man; integrate Pac-Man into the controller harness (it currently lives in `phase5`, absent from
  `nonreg_allgames.ADAPT` — that gap errored earlier). No Pac-Man fork.
- **No hand constants**; **all-5 non-reg after every shared change** (the other four must not regress).
- **Honest outcomes.** Pac-Man is the hard perception case (dense maze + 4 near-identical ghosts). Invest to make the
  proposer work — the distinct sprites are the enabler — but MEASURE honestly; if after real effort the proposer
  can't clear the floor, document it as the one open gap (like combat-perceived), don't fake a pass.

## PHASE A — Pac-Man perception-only (gated, cheapest-first).

### A1 — Train a Pac-Man proposer.
Self-supervised on renders (transport-recon + coverage; K=8; in_ch=4 M1), per-game checkpoint `proposer_pacman.pt`
(perception seed is per-game per the audit). The FA.3 distinct silhouettes are the enabler — a ROUND Pac-Man
(`simulator/render.py _disc`), DOME ghosts, SQUARE walls, plus M1 colour (yellow Pac-Man / coloured ghosts / blue
walls). Use them: the proposer must separate the movers (Pac-Man + ghosts) from the dense static field (walls +
pellets). Consider colour/motion-aware training if plain transport-recon over-fits the wall lattice.

### A2 — Perceived-seed probe (the go/no-go). 
Run `perceived_seed_probe.py`-style scoring vs the eval-only groundtruth. **Report GHOST recall specifically** (the
movers that must become slots), not just aggregate — plus Pac-Man recall, precision, and median match error. Bar:
ghost recall high enough to seed the mover slots (target ≳0.7; pellets/walls are FIELD, not slots, so they don't
count against it). If ghost recall is too low, that caps play — say so, and try the colour/motion fix before
concluding.

### A3 — Perceived state + controller for Pac-Man.
Extend `perceived_state.py` / `perceived_controller.py`: perceived detections → agency effector (Pac-Man, found by
action→displacement) → mover salience (nearest/most-threatening ghosts) → finite-diff velocity → the W3 field carries
pellets+walls (occupancy) → multi-channel value + horizon-AWR → action. Demonstration teacher for data-gen (the
phase-5 Pac-Man heuristic, may read g.info — data source only). Reuse the unified value/AWR verbatim; no Pac-Man-
specific model code.

### A4 — Deployed play (no oracle). 
Play perception-only; action ← learned policy on the perceived state; `g.info` only in the ADAPT `win()` scorer
(cleared the pellets). Report **PERCEIVED WIN% vs random** (n≥24) and a play GIF. *PASS iff* it beats the random
floor perception-only (clears pellets, avoids ghosts). If it lands near random because the proposer can't hold the
ghosts, that is the documented Pac-Man-perceived gap.

## PHASE B — Close Section 1.

### B1 — All-5 non-regression + snapshot.
Run BOTH: `full_architecture/nonreg.py` (oracle controller + BFO, all 5) AND the perceived controller (all 5).
Emit the consolidated 5-game table: per game — world-model BFO verdict, oracle WIN% vs random, perceived WIN% vs
random. Snapshot the per-game scorecard + a play GIF into each phase's `results/nonreg_snapshot/<date>/`. The four
existing games must match-or-beat their recorded baseline.

### B2 — Reproducible release.
A getting-started so a fresh clone reproduces the ladder: one command trains/evaluates all 5 through
`full_architecture/`, a `README` (setup, the one command, the expected 5-game scorecard), and the reproducible
non-reg. Build on the GitHub repo already pushed (the `.pkl` caches are gitignored; checkpoints/results kept). Verify
the command runs end-to-end from a clean state.

### B3 — Output the final numbers for the reviewer.
Write `SECTION1_SCORECARD.md`: the consolidated 5-game table (BFO · oracle WIN% · perceived WIN%), the Pac-Man
proposer probe (ghost recall etc.), and a one-line honest status per game — including the documented gaps
(Combat-perceived at chance = perception precision; Pac-Man-perceived per A4). This is what the reviewer folds into
the paper Section 1 and `full_architecture_reference.tex`.

## Persist
`phase5/PHASE5_REPORT.md` (Pac-Man perception-only: proposer, probe, controller, play) + `SECTION1_SCORECARD.md` +
the snapshots + the reproducible release. Update memory ([[full-architecture-unification]], [[phase5-pacman-plan]],
[[roadmap-section1-section2]]). **Honest headline either way:** "all five games play perception-only in one
architecture" if Pac-Man clears the floor; "four play perception-only; Pac-Man's world model is unified and its
perceived seed is the one open gap" if the proposer can't hold the dense maze — both are a clean Section-1 close.
Reviewer then finalizes the paper Section 1 + the reference doc from `SECTION1_SCORECARD.md`.
