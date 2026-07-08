# Phase 5 — Pac-Man perception-only (unified architecture)

Pac-Man is now in the ONE unified architecture, perception-only, like the other four games — no fork. This closes
the five-game ladder. The hard perception case (dense wall+pellet maze + 4 near-identical ghosts) worked because of
the FA.3 distinct sprites (round Pac-Man `_disc`, dome ghosts, square walls) + M1 colour.

## A1 — proposer (`phase0/proposer_pacman.pt`)
Trained self-supervised on Pac-Man renders (transport-recon + motion∪chroma coverage; K=8, in_ch=4 M1). Per-game
checkpoint (the perception seed stays per-game per the audit). `train_proposer.ACTS['pacman']` added so the proposer
sees Pac-Man + ghosts move.

## A2 — perceived-seed probe (`full_architecture/PACMAN_SEED_PROBE.md`) — GO
| metric | value |
|---|---|
| **GHOST recall** (movers → slots) | **86%** (bar ≳70%) |
| Pac-Man (effector) recall | 99% |
| precision · median err | 56% · 3.5px |
Pellets + walls are FIELD (W3 occupancy), not slots → excluded. The distinct sprites + colour separate the movers
from the dense static field — the proposer holds the 4 near-identical ghosts (the OP-1 case), the enabler working.

## A3 — perceived state + controller (no Pac-Man-specific model code)
Extended `perception._PROP`, `perceived_controller.MAXSTEP`, and `nonreg_allgames.ADAPT['pacman']` (acts
NOOP/UP/DOWN/LEFT/RIGHT; phase-5 `pac_heur` as the data-gen teacher; win = score≥300 ≈ 30 pellets survived — a
reachable competent-progress bar; full clear is the deferred hard goal). Deployed path: proposer detections →
agency effector (Pac-Man) → mover salience (ghosts) → finite-diff velocity → multi-channel value + horizon-AWR →
action. `g.info` only in the eval-only win() scorer + the data-gen teacher ([[oracle-is-datagen-only]]).

## A4 — deployed play, no oracle (`pacman_perceived.gif`)
**PERCEIVED 50% (15/30) vs random 30% (9/30)** at the competent bar; median score **290 vs 185** (eats ~57% more
pellets, survives longer). Beats the random floor perception-only — clears pellets, avoids ghosts. PASS. The
sophisticated multi-ghost attention / arbitration planner is explicitly deferred (thin per-entity slots suffice for
basic play). World-model BFO: PASS (FA.3, continuant R² 1.00, slot-std low-but-decodable).

## Status
All FIVE games play perception-only in one architecture. Pac-Man was the expected hard perception case and it
cleared the floor; the remaining open gap is Combat-perceived (~chance = perception precision, separately
documented). See `../SECTION1_SCORECARD.md` for the consolidated table.
